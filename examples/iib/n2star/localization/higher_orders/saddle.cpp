// Zero-mass derivatives f_2..f_10 of the planar N=2* free energy log Z/N^2, at 33 values of lambda. C++17, no libraries beyond libm.
// e=(ma)^2. The only unknown saddle coefficients used are to e^2.
// Kernel and normalization of the planar saddle-point equation of the N=2* matrix integral.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace std;
using V=vector<double>;
constexpr double pi=3.14159265358979323846264338;
struct Sum { double v=0,c=0;
 void add(double x){double y=x-c,t=v+y;c=(t-v)-y;v=t;}
};
struct J {array<double,6> a{};
 J(double x=0){a[0]=x;}
 double& operator[](int i){return a[i];}
};
J operator+(J x,J y){for(int i=0;i<=5;i++)x[i]+=y[i];return x;}
J operator-(J x,J y){for(int i=0;i<=5;i++)x[i]-=y[i];return x;}
J operator*(J x,J y){J z;for(int i=0;i<=5;i++)for(int j=0;j<=5-i;j++)z[i+j]+=x[i]*y[j];return z;}
J operator/(J x,J y){J z;for(int i=0;i<=5;i++){for(int j=1;j<=i;j++)x[i]-=y[j]*z[i-j];z[i]=x[i]/y[0];}return z;}
J ex(J x){J z(exp(x[0]));for(int i=1;i<=5;i++){for(int j=1;j<=i;j++)z[i]+=j*x[j]*z[i-j];z[i]/=i;}return z;}
struct Node {double s,weight;};
vector<Node> quadrature(double mu,bool fine){
 const int m=fine?18:14;double end=(fine?80:64)*mu;
 int np=ceil(end/(fine?3.5:5.0));double h=end/np;
 vector<Node> nodes(np*m);
 for(int i=0;i<m;i++){
   double z=cos(pi*(i+.75)/(m+.5)),d=0;
   for(int t=0;t<10;t++){
     double p=1,q=0;
     for(int l=1;l<=m;l++){double r=q;q=p;p=((2*l-1)*z*q-(l-1)*r)/l;}
     d=m*(z*p-q)/(z*z-1);z-=p/d;
   }
   for(int k=0;k<np;k++)nodes[k*m+i]={h*(k+(1-z)/2),h/((1-z*z)*d*d)};
 }
 return nodes;
}
// Store a_0=J0, a_n=2(-1)^n J_{2n}. Downward recursion at small
// argument is normalized with J0+2 sum_{n>0} J_{2n}=1.
void bessel(double s,V& a){
 int N=int(a.size());
 if(s>2*N+4){
   double p=j0(s),q=j1(s);a[0]=p;
   for(int k=2;k<=2*N-2;k++){double t=(2*(k-1)/s)*q-p;p=q;q=t;
      if(!(k&1))a[k/2]=(k%4?-2:2)*q;}
 }else{
   fill(a.begin(),a.end(),0.);
   int top=int(s+12*cbrt(s)+44);
   double p=0,q=1,norm=0;
   for(int k=top;k>=0;k--){
     if(abs(q)>1e140){p*=1e-140;q*=1e-140;norm*=1e-140;for(auto& r:a)r*=1e-140;}
     if(!(k&1)){double v=k?2*q:q;norm+=v;if(k/2<N)a[k/2]=(k%4?-v:v);}
     double t=(2*k/s)*q-p;p=q;q=t;
   }
   for(auto& v:a)v/=norm;
 }
}
double dot(const V& a,const V& b){double v=0;for(size_t i=1;i<a.size();i++)v+=a[i]*b[i];return v;}
void solve(double lambda,bool fine){
 double mu=sqrt(lambda)/(2*pi);
 int N=ceil((fine?32:20)*sqrt(mu)+12);
 auto grid=quadrature(mu,fine);
 V a(N),r1(N),r2(N);
 J t,e;e[1]=1;
 double tail=0;
 for(int p=1;p<=2;p++){
   vector<Sum> x(N);
   for(auto node:grid){
     bessel(node.s,a);
     double w=node.s/mu, v=w/(2*sinh(.5*w)),a0=a[0]-.5*a[1];
     double coeff=p==1?a0:dot(a,r1)+a0*((w/tanh(.5*w)-2)*t[1]-w*w/12);
     double fac=2*node.weight/node.s*v*v*coeff;
     for(int n=1;n<N;n++)x[n].add(fac*a[n]);
   }
   Sum b;for(int n=1;n<N;n++)b.add(-n*x[n].v);
   t[p]=.5*b.v-(p==2?t[1]*t[1]:0.);
   V& r=p==1?r1:r2;
   for(int n=1;n<N;n++){r[n]=-.5*n*x[n].v;if(n>=N-3)tail=max(tail,abs(r[n]));}
   r[1]-=.5*b.v;
 }
 J rr(.5);rr[1]=r1[1];rr[2]=r2[1];
 J S=ex(2*t)*rr-t;
 for(int n=1;n<N;n++){
    J r(n==1?-.5:0);r[1]=r1[n];r[2]=r2[n];S=S+(1./n)*r*r;
 }
 array<Sum,6> integral{};
 J invbeta=ex(0-t);
 for(auto node:grid){
   bessel(node.s,a);
   J f(a[0]-.5*a[1]); f[1]=dot(a,r1);f[2]=dot(a,r2);
   J w=(node.s/mu)*invbeta;
   J den=ex(.5*w)-ex(-.5*w);
   den[0]=2*sinh(.5*w[0]);
   J v=w/den,y=e*w*w;
   J g=1+y*(-1./12+y*(1./360+y*(-1./20160+y*(1./1814400))));
   J z=e*v*v*(g*f*f-1.);
   for(int j=1;j<=5;j++)integral[j].add(node.weight/node.s*z[j]);
 }
 printf("%.17g %d %d %d %.3e",lambda,int(fine),N,int(grid.size()),tail);
 double fac=1;
 for(int j=1;j<=5;j++){fac*=(2*j-1)*(2*j);printf(" %.17g",-fac*(S[j]+integral[j].v));}
 puts("");fflush(stdout);
}
int main(int argc,char**argv){
 printf("# lambda fine modes nodes tail f2 f4 f6 f8 f10\n");
 for(int i=0;i<=32;i++){
   if(argc>1&&i!=atoi(argv[1]))continue;
   double x=(.55+.45*cos(i*pi/32))/sqrt(1000.);
   double lam=i==0?1000:i==32?100000:1/(x*x);
   solve(lam,false);solve(lam,true);
 }
 return 0;
}
