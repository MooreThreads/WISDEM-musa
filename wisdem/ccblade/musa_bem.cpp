/*
 * A deliberately small MUSA implementation of the radial-station portion of
 * CCBlade's _bem module.
 *
 * The Fortran extension remains the default CPU implementation.  This file is
 * compiled separately with mcc and is called only through musa.py.  The
 * bridge accepts pointers owned by torch MUSA tensors; it never allocates or
 * copies host/device staging buffers.  The public entry points synchronize
 * before returning so callers can use the results immediately.
 */

#include <math.h>
#include <stdint.h>

#include <musa_runtime.h>

namespace {

constexpr int kMaxDirections = 16;

/* A compact forward-mode dual number used by both kernels.  Keeping the
 * derivative directions in the station-major input tensors lets one launch
 * compute values and all requested directional derivatives together. */
struct Dual {
  double v;
  double d[kMaxDirections];

  __device__ explicit Dual(double value = 0.0) : v(value) {
    for (int j = 0; j < kMaxDirections; ++j) d[j] = 0.0;
  }
};

__device__ inline Dual dual_from(const double *values, const double *directions,
                                 int n, int ndirs, int station) {
  Dual x(values[station]);
  if (directions != nullptr) {
    for (int j = 0; j < ndirs; ++j) x.d[j] = directions[j * n + station];
  }
  return x;
}

__device__ inline Dual operator+(const Dual &a, const Dual &b) {
  Dual out(a.v + b.v);
  for (int j = 0; j < kMaxDirections; ++j) out.d[j] = a.d[j] + b.d[j];
  return out;
}

__device__ inline Dual operator-(const Dual &a, const Dual &b) {
  Dual out(a.v - b.v);
  for (int j = 0; j < kMaxDirections; ++j) out.d[j] = a.d[j] - b.d[j];
  return out;
}

__device__ inline Dual operator-(const Dual &a) {
  Dual out(-a.v);
  for (int j = 0; j < kMaxDirections; ++j) out.d[j] = -a.d[j];
  return out;
}

__device__ inline Dual operator*(const Dual &a, const Dual &b) {
  Dual out(a.v * b.v);
  for (int j = 0; j < kMaxDirections; ++j)
    out.d[j] = a.d[j] * b.v + a.v * b.d[j];
  return out;
}

__device__ inline Dual operator/(const Dual &a, const Dual &b) {
  Dual out(a.v / b.v);
  const double inv = 1.0 / (b.v * b.v);
  for (int j = 0; j < kMaxDirections; ++j)
    out.d[j] = (a.d[j] * b.v - a.v * b.d[j]) * inv;
  return out;
}

__device__ inline Dual operator+(const Dual &a, double b) { return a + Dual(b); }
__device__ inline Dual operator+(double a, const Dual &b) { return Dual(a) + b; }
__device__ inline Dual operator-(const Dual &a, double b) { return a - Dual(b); }
__device__ inline Dual operator-(double a, const Dual &b) { return Dual(a) - b; }
__device__ inline Dual operator*(const Dual &a, double b) { return a * Dual(b); }
__device__ inline Dual operator*(double a, const Dual &b) { return Dual(a) * b; }
__device__ inline Dual operator/(const Dual &a, double b) { return a / Dual(b); }
__device__ inline Dual operator/(double a, const Dual &b) { return Dual(a) / b; }

__device__ inline Dual dsin(const Dual &x) {
  Dual out(::sin(x.v));
  const double scale = ::cos(x.v);
  for (int j = 0; j < kMaxDirections; ++j) out.d[j] = scale * x.d[j];
  return out;
}

__device__ inline Dual dcos(const Dual &x) {
  Dual out(::cos(x.v));
  const double scale = -::sin(x.v);
  for (int j = 0; j < kMaxDirections; ++j) out.d[j] = scale * x.d[j];
  return out;
}

__device__ inline Dual dexp(const Dual &x) {
  const double value = ::exp(x.v);
  Dual out(value);
  for (int j = 0; j < kMaxDirections; ++j) out.d[j] = value * x.d[j];
  return out;
}

__device__ inline Dual dsqrt(const Dual &x) {
  const double value = ::sqrt(x.v);
  Dual out(value);
  if (value != 0.0) {
    for (int j = 0; j < kMaxDirections; ++j) out.d[j] = x.d[j] / (2.0 * value);
  }
  return out;
}

__device__ inline Dual dacos(const Dual &x) {
  Dual out(::acos(x.v));
  const double denom = ::sqrt(1.0 - x.v * x.v);
  if (denom != 0.0) {
    for (int j = 0; j < kMaxDirections; ++j) out.d[j] = -x.d[j] / denom;
  }
  return out;
}

__device__ inline void write_dual(const Dual &x, double *value,
                                  double *directions, int n, int ndirs,
                                  int station) {
  value[station] = x.v;
  if (directions != nullptr) {
    for (int j = 0; j < ndirs; ++j) directions[j * n + station] = x.d[j];
  }
}

__device__ inline Dual relative_wind_value(const Dual &phi, const Dual &a,
                                           const Dual &ap, const Dual &vx,
                                           const Dual &vy, const Dual &pitch,
                                           const Dual &chord, const Dual &theta,
                                           const Dual &rho, const Dual &mu,
                                           Dual *alpha, Dual *re) {
  *alpha = phi - theta - pitch;

  Dual w;
  if (::fabs(a.v) > 10.0) {
    w = vy * (1.0 + ap) / dcos(phi);
  } else if (::fabs(ap.v) > 10.0) {
    w = vx * (1.0 - a) / dsin(phi);
  } else {
    w = dsqrt(vx * (1.0 - a) * (vx * (1.0 - a)) +
              vy * (1.0 + ap) * (vy * (1.0 + ap)));
  }
  *re = rho * w * chord / mu;
  return w;
}

__device__ inline void induction_value(
    const Dual &r, const Dual &chord, const Dual &rhub, const Dual &rtip,
    const Dual &phi, const Dual &cl, const Dual &cd, int blades,
    const Dual &vx, const Dual &vy, int use_cd, int hub_loss, int tip_loss,
    int wake_rotation, Dual *fzero, Dual *a, Dual *ap) {
  const Dual pi(3.1415926535897932384626433832795);
  const Dual sigma_p = (static_cast<double>(blades) / (2.0 * pi)) * chord / r;
  const Dual sphi = dsin(phi);
  const Dual cphi = dcos(phi);

  Dual cn;
  Dual ct;
  if (!use_cd) {
    cn = cl * cphi;
    ct = cl * sphi;
  } else {
    cn = cl * cphi + cd * sphi;
    ct = cl * sphi - cd * cphi;
  }

  Dual ftip(1.0);
  if (tip_loss) {
    const Dual factor = (static_cast<double>(blades) / 2.0) * (rtip - r) /
                        (r * sphi);
    ftip = (2.0 / pi) * dacos(dexp(-factor));
  }
  Dual fhub(1.0);
  if (hub_loss) {
    const Dual factor = (static_cast<double>(blades) / 2.0) * (r - rhub) /
                        (rhub * sphi);
    fhub = (2.0 / pi) * dacos(dexp(-factor));
  }
  const Dual f = ftip * fhub;

  const Dual k = sigma_p * cn / (4.0 * f * sphi * sphi);
  Dual kp = sigma_p * ct / (4.0 * f * sphi * cphi);

  if (phi.v > 0.0) {
    if (k.v <= 2.0 / 3.0) {
      *a = k / (1.0 + k);
    } else {
      const Dual g1 = 2.0 * f * k - (10.0 / 9.0 - f);
      const Dual g2 = 2.0 * f * k - (4.0 / 3.0 - f) * f;
      const Dual g3 = 2.0 * f * k - (25.0 / 9.0 - 2.0 * f);
      if (::fabs(g3.v) < 1e-6) {
        *a = 1.0 - 1.0 / (2.0 * dsqrt(g2));
      } else {
        *a = (g1 - dsqrt(g2)) / g3;
      }
    }
  } else {
    if (k.v > 1.0) {
      *a = k / (k - 1.0);
    } else {
      *a = Dual(0.0);
    }
  }

  *ap = kp / (1.0 - kp);
  if (!wake_rotation) {
    /* The Fortran symbol clears both the returned induction and the
     * tangential momentum term before forming fzero. */
    *ap = Dual(0.0);
    kp = Dual(0.0);
  }

  const Dual lambda_r = vy / vx;
  if (phi.v > 0.0) {
    *fzero = sphi / (1.0 - *a) - cphi / lambda_r * (1.0 - kp);
  } else {
    *fzero = sphi * (1.0 - k) - cphi / lambda_r * (1.0 - kp);
  }
}

__global__ void relative_wind_kernel(
    int n, int ndirs, const double *phi, const double *phid, const double *a,
    const double *ad, const double *ap, const double *apd, const double *vx,
    const double *vxd, const double *vy, const double *vyd, const double *pitch,
    const double *pitchd, const double *chord, const double *chordd,
    const double *theta, const double *thetad, const double *rho,
    const double *rhod, const double *mu, const double *mud, double *alpha,
    double *alphad, double *w, double *wd, double *re, double *red) {
  const int station = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (station >= n) return;

  Dual alpha_dual;
  Dual re_dual;
  const Dual w_dual = relative_wind_value(
      dual_from(phi, phid, n, ndirs, station),
      dual_from(a, ad, n, ndirs, station),
      dual_from(ap, apd, n, ndirs, station),
      dual_from(vx, vxd, n, ndirs, station),
      dual_from(vy, vyd, n, ndirs, station),
      dual_from(pitch, pitchd, n, ndirs, station),
      dual_from(chord, chordd, n, ndirs, station),
      dual_from(theta, thetad, n, ndirs, station),
      dual_from(rho, rhod, n, ndirs, station),
      dual_from(mu, mud, n, ndirs, station), &alpha_dual, &re_dual);

  write_dual(alpha_dual, alpha, alphad, n, ndirs, station);
  write_dual(w_dual, w, wd, n, ndirs, station);
  write_dual(re_dual, re, red, n, ndirs, station);
}

__global__ void induction_kernel(
    int n, int ndirs, const double *r, const double *rd, const double *chord,
    const double *chordd, const double *rhub, const double *rhubd,
    const double *rtip, const double *rtipd, const double *phi,
    const double *phid, const double *cl, const double *cld, const double *cd,
    const double *cdd, const double *vx, const double *vxd, const double *vy,
    const double *vyd, int blades, int use_cd, int hub_loss, int tip_loss,
    int wake_rotation, double *fzero, double *fzerod, double *a, double *ad,
    double *ap, double *apd) {
  const int station = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (station >= n) return;

  Dual fzero_dual;
  Dual a_dual;
  Dual ap_dual;
  induction_value(
      dual_from(r, rd, n, ndirs, station),
      dual_from(chord, chordd, n, ndirs, station),
      dual_from(rhub, rhubd, n, ndirs, station),
      dual_from(rtip, rtipd, n, ndirs, station),
      dual_from(phi, phid, n, ndirs, station),
      dual_from(cl, cld, n, ndirs, station),
      dual_from(cd, cdd, n, ndirs, station), blades,
      dual_from(vx, vxd, n, ndirs, station),
      dual_from(vy, vyd, n, ndirs, station), use_cd, hub_loss, tip_loss,
      wake_rotation, &fzero_dual, &a_dual, &ap_dual);

  write_dual(fzero_dual, fzero, fzerod, n, ndirs, station);
  write_dual(a_dual, a, ad, n, ndirs, station);
  write_dual(ap_dual, ap, apd, n, ndirs, station);
}

/* Return a stable, caller-visible error instead of throwing from a native
 * entry point.  1 is an invalid argument, 2 is a non-device pointer, and
 * 100+ is a MUSA runtime error. */
int validate_device_pointer(const void *ptr, int device) {
  if (ptr == nullptr) return 1;
  musaPointerAttributes attributes;
  const musaError_t status = musaPointerGetAttributes(&attributes, ptr);
  if (status != musaSuccess || attributes.type != musaMemoryTypeDevice ||
      attributes.device != device)
    return 2;
  return 0;
}

int validate_common(const void *const *pointers, int count, int n, int ndirs) {
  if (n <= 0 || ndirs < 0 || ndirs > kMaxDirections) return 1;
  int device = -1;
  if (musaGetDevice(&device) != musaSuccess) return 100;
  for (int i = 0; i < count; ++i) {
    const int status = validate_device_pointer(pointers[i], device);
    if (status != 0) return status;
  }
  return 0;
}

}  // namespace

extern "C" int ccblade_musa_relative_wind(
    int n, int ndirs, const double *phi, const double *phid, const double *a,
    const double *ad, const double *ap, const double *apd, const double *vx,
    const double *vxd, const double *vy, const double *vyd, const double *pitch,
    const double *pitchd, const double *chord, const double *chordd,
    const double *theta, const double *thetad, const double *rho,
    const double *rhod, const double *mu, const double *mud, double *alpha,
    double *alphad, double *w, double *wd, double *re, double *red) {
  const void *pointers[] = {phi, a, ap, vx, vy, pitch, chord, theta, rho,
                            mu, alpha, w, re};
  int status = validate_common(pointers, sizeof(pointers) / sizeof(pointers[0]),
                               n, ndirs);
  if (status != 0) return status;
  if (ndirs > 0) {
    const void *derivatives[] = {phid, ad, apd, vxd, vyd, pitchd, chordd,
                                 thetad, rhod, mud, alphad, wd, red};
    status = validate_common(derivatives,
                             sizeof(derivatives) / sizeof(derivatives[0]), n,
                             ndirs);
    if (status != 0) return status;
  }

  const int threads = 128;
  const int blocks = (n + threads - 1) / threads;
  relative_wind_kernel<<<blocks, threads>>>(
      n, ndirs, phi, phid, a, ad, ap, apd, vx, vxd, vy, vyd, pitch, pitchd,
      chord, chordd, theta, thetad, rho, rhod, mu, mud, alpha, alphad, w, wd,
      re, red);
  musaError_t error = musaGetLastError();
  if (error != musaSuccess) return 100 + static_cast<int>(error);
  error = musaDeviceSynchronize();
  if (error != musaSuccess) return 100 + static_cast<int>(error);
  return 0;
}

extern "C" int ccblade_musa_induction_factors(
    int n, int ndirs, const double *r, const double *rd, const double *chord,
    const double *chordd, const double *rhub, const double *rhubd,
    const double *rtip, const double *rtipd, const double *phi,
    const double *phid, const double *cl, const double *cld, const double *cd,
    const double *cdd, const double *vx, const double *vxd, const double *vy,
    const double *vyd, int blades, int use_cd, int hub_loss, int tip_loss,
    int wake_rotation, double *fzero, double *fzerod, double *a, double *ad,
    double *ap, double *apd) {
  const void *pointers[] = {r, chord, rhub, rtip, phi, cl, cd, vx, vy,
                            fzero, a, ap};
  int status = validate_common(pointers, sizeof(pointers) / sizeof(pointers[0]),
                               n, ndirs);
  if (status != 0) return status;
  if (ndirs > 0) {
    const void *derivatives[] = {
        rd,    chordd, rhubd, rtipd, phid, cld, cdd,
        vxd,   vyd,    fzerod, ad,    apd,
    };
    status = validate_common(derivatives,
                             sizeof(derivatives) / sizeof(derivatives[0]), n,
                             ndirs);
    if (status != 0) return status;
  }

  const int threads = 128;
  const int blocks = (n + threads - 1) / threads;
  induction_kernel<<<blocks, threads>>>(
      n, ndirs, r, rd, chord, chordd, rhub, rhubd, rtip, rtipd, phi, phid, cl,
      cld, cd, cdd, vx, vxd, vy, vyd, blades, use_cd, hub_loss, tip_loss,
      wake_rotation, fzero, fzerod, a, ad, ap, apd);
  musaError_t error = musaGetLastError();
  if (error != musaSuccess) return 100 + static_cast<int>(error);
  error = musaDeviceSynchronize();
  if (error != musaSuccess) return 100 + static_cast<int>(error);
  return 0;
}

extern "C" int ccblade_musa_device(void) {
  int device = -1;
  if (musaGetDevice(&device) != musaSuccess) return -1;
  return device;
}
