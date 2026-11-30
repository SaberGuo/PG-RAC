#pragma once
#include <Eigen/Dense>
#include <array>
#include <vector>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <limits>
#include "inner_value_v4.h"
class NonlinearAllocator {
 public:
 using V=Eigen::VectorXd;using M=Eigen::MatrixXd;
 V plan=V::Zero(24);std::array<double,16>state{};std::array<double,19>context{};
 Eigen::Vector3d axis{-.48257130821713534,.08670044528934921,.871554912369526},referenceU{.341209062,.98,.972526290};
 double spin=17.906183162549237,qn=10,qw=.03,qf=.1,ru=.01,horizon=.2,homotopy=0,badRateLimit=3,badRatePenalty=100,lastCost=0,lastMs=0;int iterations=5,qpIterations=0,residualDimension=152;bool started=false,referenceSchedule=true;
 std::vector<casadi_real>work;std::vector<casadi_int>iwork;
 NonlinearAllocator(){
  if(inner_value_sparsity_in(0)[0]!=16||inner_value_sparsity_in(1)[0]!=24||inner_value_sparsity_in(2)[0]!=19||inner_value_sparsity_out(0)[0]!=152)throw std::runtime_error("nonlinear prediction ABI mismatch");
  casadi_int a,b,iw,w;inner_value_work(&a,&b,&iw,&w);work.resize(w);iwork.resize(iw);reset();
 }
 void reset(){for(int j=0;j<8;j++)plan.segment<3>(3*j)=referenceU;started=false;}
 V residual(const V&u){
  std::array<const casadi_real*,inner_value_SZ_ARG>arg{};std::array<casadi_real*,inner_value_SZ_RES>res{};V r(residualDimension);arg[0]=state.data();arg[1]=u.data();arg[2]=context.data();res[0]=r.data();int status=inner_value(arg.data(),res.data(),iwork.data(),work.data(),0);if(status)r.setConstant(std::numeric_limits<double>::quiet_NaN());return r;
 }
 double cost(const V&u){V r=residual(u);return r.allFinite()?.5*r.squaredNorm():1e100;}
 V box(const M&H,const V&b,const V&initial){
  V x=initial.cwiseMax(0.).cwiseMin(1.);std::array<int,24>active{};for(int i=0;i<24;i++)active[i]=x[i]<=1e-9?-1:(x[i]>=1-1e-9?1:0);
  for(int count=0;count<100;count++){
   qpIterations++;std::vector<int>free;for(int i=0;i<24;i++)if(active[i]==0)free.push_back(i);V bar=x;
   if(!free.empty()){
    M Hf(free.size(),free.size());V bf(free.size());for(int i=0;i<int(free.size());i++){bf[i]=b[free[i]];for(int j=0;j<24;j++)if(active[j]!=0)bf[i]-=H(free[i],j)*x[j];for(int j=0;j<int(free.size());j++)Hf(i,j)=H(free[i],free[j]);}
    V z=Hf.ldlt().solve(bf);if(!z.allFinite())return x;for(int i=0;i<int(free.size());i++)bar[free[i]]=z[i];
   }
   V d=bar-x;double alpha=1.;int hit=-1;
   for(int i=0;i<24;i++){double r=1.;if(d[i]>1e-12)r=(1-x[i])/d[i];if(d[i]<-1e-12)r=-x[i]/d[i];if(r<alpha){alpha=std::max(0.,r);hit=i;}}
   if(alpha<1-1e-10&&hit>=0){x=(x+alpha*d).cwiseMax(0.).cwiseMin(1.);active[hit]=d[hit]>0?1:-1;continue;}
   x=bar.cwiseMax(0.).cwiseMin(1.);V grad=H*x-b;double violation=1e-7;int release=-1;
   for(int i=0;i<24;i++){double v=active[i]==-1?-grad[i]:(active[i]==1?grad[i]:-1e100);if(v>violation){violation=v;release=i;}}
   if(release<0)return x;active[release]=0;
  }return x;
 }
 std::pair<V,double>optimize(V u,int steps){
  double mu=.003,current=cost(u);
  for(int k=0;k<steps;k++){
   V r=residual(u);if(!r.allFinite())break;M J(residualDimension,24);for(int j=0;j<24;j++){V next=u;next[j]+=1e-5;J.col(j)=(residual(next)-r)/1e-5;}if(!J.allFinite())break;
   M HH=J.transpose()*J;V gradient=J.transpose()*r;M H=HH;for(int j=0;j<24;j++)H(j,j)+=mu*(HH(j,j)+1);V candidate=box(H,H*u-gradient,u),d=candidate-u;if(d.norm()<1e-5)break;bool accepted=false;
   for(double fraction:{1.,.5,.25,.125,.0625}){V trial=(u+fraction*d).cwiseMax(0.).cwiseMin(1.);double c=cost(trial);if(c<current-1e-9){u=trial;current=c;accepted=true;break;}}
   if(accepted)mu=std::max(1e-5,mu*.6);else mu*=10;
  }return {u,current};
 }
 Eigen::Vector3d solve(const std::array<double,16>&s,double requestedForce,double mass){
  auto start=std::chrono::steady_clock::now();state=s;double ratio=referenceSchedule?std::clamp(requestedForce/(mass*9.8),.5,1/referenceU.maxCoeff()/referenceU.maxCoeff()):1.;double root=std::sqrt(ratio);context={axis.x(),axis.y(),axis.z(),root*spin*axis.x(),root*spin*axis.y(),root*spin*axis.z(),referenceSchedule?mass*9.8*ratio:requestedForce,qn,qw,qf,ru,horizon,1.535/mass,root*referenceU.x(),root*referenceU.y(),root*referenceU.z(),homotopy,badRateLimit,badRatePenalty};qpIterations=0;
  if(!started){
   auto best=optimize(plan,5);
   for(Eigen::Vector3d seed:{Eigen::Vector3d(0,.8,1),Eigen::Vector3d(0,1,1),Eigen::Vector3d(1,.3,.3)}){V u=plan;u.head<3>()=seed;auto candidate=optimize(u,5);if(candidate.second<best.second)best=std::move(candidate);}plan=best.first;started=true;
  }else{
   V old=plan;double fraction=std::min(1.,.02/(horizon/8));for(int j=0;j<7;j++)plan.segment<3>(3*j)=old.segment<3>(3*j)*(1-fraction)+old.segment<3>(3*(j+1))*fraction;
  }
  auto result=optimize(plan,iterations);if(result.first.allFinite()){plan=result.first.cwiseMax(0.).cwiseMin(1.);lastCost=result.second;}lastMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();return plan.head<3>();
 }
};
