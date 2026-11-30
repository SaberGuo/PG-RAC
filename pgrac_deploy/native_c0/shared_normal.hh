#pragma once
#include <Eigen/Dense>
#include <cmath>
// Existing training SO(3) controller, now shared by the native execution side.
// Inputs are world acceleration (without gravity), FLU attitude/body rates.
inline Eigen::Vector4d sharedNormalForces(const Eigen::Matrix3d&R,
 const Eigen::Vector3d&w,const Eigen::Vector3d&a,double yaw,double mass,
 const Eigen::Matrix3d&I,const Eigen::Matrix4d&invG,double maxForce){
 Eigen::Vector3d f=a+Eigen::Vector3d(0,0,9.81),up=f/f.norm();
 Eigen::Vector3d heading(std::cos(yaw),std::sin(yaw),0),left=up.cross(heading);
 left/=std::max(left.norm(),1e-8);Eigen::Matrix3d rd;
 rd.col(0)=left.cross(up);rd.col(1)=left;rd.col(2)=up;
 Eigen::Matrix3d sk=.5*(rd.transpose()*R-R.transpose()*rd);
 Eigen::Vector3d er(sk(2,1),sk(0,2),sk(1,0));
 Eigen::Vector3d torque=-er.cwiseProduct(Eigen::Vector3d(1.5,1.5,.8))
  -w.cwiseProduct(Eigen::Vector3d(.35,.35,.25))+w.cross(I*w);
 Eigen::Vector4d wanted;wanted<<mass*f.dot(R.col(2)),torque;
 return(invG*wanted).cwiseMax(.05).cwiseMin(maxForce);
}
