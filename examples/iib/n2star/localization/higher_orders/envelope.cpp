// Same Fourier kernel. Solve for the full saddle through e^4 separately,
// then use the mass derivative at fixed density (the envelope theorem).
#define main unused_stationary_main
#include "saddle.cpp"
#undef main

void envelope(double lambda){
 const double mu=sqrt(lambda)/(2*pi);
 int N=ceil(26*sqrt(mu)+15);
 auto grid=quadrature(mu,true);
 V a(N);
 vector<J> r(N);r[0]=1.;r[1]=-.5;
 J b(1),e;e[1]=1;
 double tail=0;
 for(int p=1;p<=5;p++){
   // u = 1/beta, u^2 b = 1
   J u(1);
   for(int j=1;j<p;j++)u[j]=-.5*(u*u*b)[j];
   vector<Sum> x(N);
   Sum deriv;
   for(auto node:grid){
     bessel(node.s,a);
     J f;
     for(int n=0;n<N;n++)for(int j=0;j<p;j++)f[j]+=a[n]*r[n][j];
     J w=(node.s/mu)*u, den=ex(w)-1;
     den[0]=expm1(w[0]);
     J k=w*w*ex(w)/(den*den);
     J y=e*w*w;
     if(p<5){
       J g=1+y*(-1./12+y*(1./360-y*(1./20160)));
       double coeff=(k*g*f)[p-1]*2*node.weight/node.s;
       for(int n=1;n<N;n++)x[n].add(coeff*a[n]);
     }
     // sinc(sqrt(e) w) multiplies the derivative.
     J sinc=1+y*(-1./6+y*(1./120+y*(-1./5040+y*(1./362880))));
     deriv.add((k*(sinc*f*f-1))[p-1]*node.weight/node.s);
   }
   if(p==1)printf("%.17g",lambda);
   printf(" %.17g",-tgamma(2*p+1)*deriv.v/p);
   if(p<5){
     Sum s;
     for(int n=1;n<N;n++){r[n][p]=-.5*n*x[n].v;s.add(2*r[n][p]);if(n>N-4)tail=max(tail,abs(r[n][p]));}
     b[p]=s.v;r[1][p]-=.5*b[p];
   }
 }
 printf(" %.4g\n",tail);
}
int main(){
 puts("# lambda f2 f4 f6 f8 f10 tail");
 for(int i=0;i<=32;i++){
   double x=(.55+.45*cos(i*pi/32))/sqrt(1000.);
   envelope(i==0?1000:i==32?100000:1/(x*x));
 }
}
