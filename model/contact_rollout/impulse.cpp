#include <algorithm>
#include <cmath>
#include <vector>

// Three contact coordinates, six rigid-body velocity coordinates.
extern "C" int solve_impulses_with_rows(
    int count, const double *jac, const double *free_velocity, const double *compliance,
    const double *mu, double *motion, double *last_change, double *force) {
    std::fill(force,force+3*count,0.0);
    std::vector<double> diagonal(9*count, 0.0);
    for (int k=0; k<count; ++k) {
        for (int a=0; a<3; ++a) for (int b=0; b<3; ++b) {
            double entry = compliance[9*k+3*a+b];
            for (int j=0; j<6; ++j) entry += jac[18*k+6*a+j]*jac[18*k+6*b+j];
            diagonal[9*k+3*a+b] = entry;
        }
    }
    for (int sweep=1; sweep<=100000; ++sweep) {
        double peak=0;
        for (int k=0; k<count; ++k) {
            const double *J=jac+18*k, *C=compliance+9*k, *D=diagonal.data()+9*k;
            double *f=force+3*k, r[3], delta[3];
            for (int a=0; a<3; ++a) {
                r[a]=free_velocity[3*k+a];
                for (int j=0; j<6; ++j) r[a]+=J[6*a+j]*motion[j];
                for (int j=0; j<3; ++j) r[a]+=C[3*a+j]*f[j];
                if (a==0 && f[0]==0 && r[0]>=0) break;
            }
            if (f[0]==0 && r[0]>=0) continue;
            double normal=std::max(0., f[0]-r[0]/D[0]);
            delta[0]=normal-f[0];
            double t=f[1]-2*(r[1]+D[3]*delta[0])/(D[4]+D[8]);
            double s=f[2]-2*(r[2]+D[6]*delta[0])/(D[4]+D[8]);
            double length=std::sqrt(t*t+s*s), limit=normal*mu[k];
            if (length>limit) { t*=limit/length; s*=limit/length; }
            delta[1]=t-f[1]; delta[2]=s-f[2];
            for (int a=0; a<3; ++a) {
                f[a]+=delta[a];
                peak=std::max(peak,std::abs(delta[a]));
                for (int j=0; j<6; ++j) motion[j]+=J[6*a+j]*delta[a];
            }
        }
        *last_change=peak;
        if (peak<1e-12) return sweep;
    }
    return 100000;
}
