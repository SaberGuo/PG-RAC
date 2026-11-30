#include "nonlinear_allocator.hh"
#include "shared_normal.hh"
#include "physics_constants.hh"
#include "native_vjp.h"
#include <cstring>
using V=Eigen::VectorXd;using M=Eigen::MatrixXd;
extern "C" {
void residual_value(const double*s,const double*u,const double*c,double*out){
 thread_local NonlinearAllocator a;std::copy(s,s+16,a.state.begin());std::copy(c,c+19,a.context.begin());Eigen::Map<const V>v(u,24);V r=a.residual(v);std::memcpy(out,r.data(),sizeof(double)*152);
}
void residual_pullback(const double*s,const double*u,const double*c,const double*g,double*out){
 thread_local std::vector<casadi_real>w;thread_local std::vector<casadi_int>iw;
 if(w.empty()){casadi_int a,b,i,n;inner_vjp_work(&a,&b,&i,&n);w.resize(n);iw.resize(i);}
 std::array<const casadi_real*,inner_vjp_SZ_ARG>a{};std::array<casadi_real*,inner_vjp_SZ_RES>r{};a[0]=s;a[1]=u;a[2]=c;a[3]=g;r[0]=out;inner_vjp(a.data(),r.data(),iw.data(),w.data(),0);
}
void native_box(const double*H,const double*b,const double*initial,double*out){
 thread_local NonlinearAllocator a;Eigen::Map<const Eigen::Matrix<double,24,24,Eigen::RowMajor>>A(H);Eigen::Map<const V>B(b,24),x(initial,24);V v=a.box(A,B,x);std::memcpy(out,v.data(),24*sizeof(double));
}
void native_replay(const double*s,const double*c,const double*previous,int started,double*out,double*cost){
 thread_local NonlinearAllocator a;std::copy(s,s+16,a.state.begin());std::copy(c,c+19,a.context.begin());a.plan=Eigen::Map<const V>(previous,24);a.horizon=c[11];
 if(!started){auto best=a.optimize(a.plan,5);for(Eigen::Vector3d seed:{Eigen::Vector3d(0,.8,1),Eigen::Vector3d(0,1,1),Eigen::Vector3d(1,.3,.3)}){V v=a.plan;v.head<3>()=seed;auto q=a.optimize(v,5);if(q.second<best.second)best=std::move(q);}a.plan=best.first;}
 else{V old=a.plan;double f=std::min(1.,.02/(a.horizon/8));for(int j=0;j<7;j++)a.plan.segment<3>(3*j)=old.segment<3>(3*j)*(1-f)+old.segment<3>(3*(j+1))*f;}
 auto result=a.optimize(a.plan,5);if(result.first.allFinite())a.plan=result.first.cwiseMax(0.).cwiseMin(1.);std::memcpy(out,a.plan.data(),24*sizeof(double));*cost=result.second;
}
void native_normal(const double*x,const double*a,double yaw,double*out){
 Eigen::Quaterniond q(x[6],x[7],x[8],x[9]);q.normalize();Eigen::Map<const Eigen::Vector3d>w(x+10),acc(a);
 Eigen::Matrix3d I;for(int i=0;i<3;i++)for(int j=0;j<3;j++)I(i,j)=INERTIA_NATIVE[i*3+j];Eigen::Matrix4d G;G.row(0).setOnes();for(int i=0;i<3;i++)for(int j=0;j<4;j++)G(i+1,j)=TORQUE_NATIVE[i*4+j];Eigen::Vector4d f=sharedNormalForces(q.toRotationMatrix(),w,acc,yaw,MASS_NATIVE,I,G.inverse(),MAX_FORCE_NATIVE);std::memcpy(out,f.data(),4*sizeof(double));
}
void native_fault_map(const double*x,const double*a,double*s,double*c){
 Eigen::Quaterniond q(x[6],x[7],x[8],x[9]);q.normalize();Eigen::Matrix3d R=q.toRotationMatrix();Eigen::Map<const Eigen::Vector3d>v(x+3),w(x+10),acc(a);Eigen::Vector3d f=acc+Eigen::Vector3d(0,0,9.81);f.z()=std::max(f.z(),3.);double h=f.head<2>().norm();if(h>.35*f.z())f.head<2>()*=.35*f.z()/h;Eigen::Vector3d nb=R.transpose()*f.normalized(),ng=R.transpose()*Eigen::Vector3d(0,0,1),vb=R.transpose()*v;
 for(int j=0;j<3;j++){s[j]=nb[j];s[j+3]=ng[j];s[j+6]=w[j];s[j+13]=vb[j];}for(int j=0;j<4;j++)s[j+9]=x[j+13]/1000;
 double upper=*std::max_element(UREF_NATIVE,UREF_NATIVE+3);double ratio=std::clamp(f.norm()/9.8,.5,1/upper/upper),root=std::sqrt(ratio);
 for(int j=0;j<3;j++){c[j]=AXIS_NATIVE[j];c[j+3]=root*CTRL_trim_spin*AXIS_NATIVE[j];c[j+13]=root*UREF_NATIVE[j];}c[6]=MASS_NATIVE*9.8*ratio;c[7]=CTRL_qn;c[8]=CTRL_qw;c[9]=CTRL_qf;c[10]=CTRL_ru;c[11]=CTRL_horizon;c[12]=1.535/MASS_NATIVE;c[16]=0;c[17]=3;c[18]=100;
}
}
