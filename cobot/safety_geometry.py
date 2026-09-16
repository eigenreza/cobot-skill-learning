"""Conservative capsule envelopes of collision geometry and point Jacobians."""

import itertools
import json
from pathlib import Path

import mujoco
import numpy as np

from .safety import Capsule


def geometry_points(model,index):
    kind=int(model.geom_type[index]);size=model.geom_size[index]
    if kind==int(mujoco.mjtGeom.mjGEOM_MESH):
        mesh=model.geom_dataid[index];start=model.mesh_vertadr[mesh];count=model.mesh_vertnum[mesh]
        points=model.mesh_vert[start:start+count].astype(float)
    else:
        if kind==int(mujoco.mjtGeom.mjGEOM_SPHERE):extent=np.repeat(size[0],3)
        elif kind==int(mujoco.mjtGeom.mjGEOM_CAPSULE):extent=np.array([size[0],size[0],size[0]+size[1]])
        elif kind==int(mujoco.mjtGeom.mjGEOM_CYLINDER):extent=np.array([size[0],size[0],size[1]])
        else:extent=size
        points=np.asarray(list(itertools.product([-1,1],repeat=3)))*extent
    rotation=np.zeros(9);mujoco.mju_quat2Mat(rotation,model.geom_quat[index])
    return points @ rotation.reshape(3,3).T+model.geom_pos[index]


def fit_capsule(points):
    points=np.asarray(points)
    center=points.mean(0)
    _,_,axes=np.linalg.svd(points-center,full_matrices=False)
    axis=axes[0];projection=(points-center) @ axis
    ends=center+np.array([projection.min(),projection.max()])[:,None]*axis
    residual=points-center-projection[:,None]*axis
    radius=float(np.linalg.norm(residual,axis=1).max()+1e-6)
    return ends,radius


class CapsuleModel:
    def __init__(self,env):
        self.env=env;self.robot=[];self.human=[]
        model=env.model
        for body in range(1,model.nbody):
            name=model.body(body).name
            if name.startswith('link') or name in {'hand','left_finger','right_finger'}:
                geometries=np.flatnonzero(model.geom_bodyid==body)
                if not len(geometries):continue
                for index in geometries:
                    endpoints,radius=fit_capsule(geometry_points(model,int(index)))
                    self.robot.append({'body':body,'points':endpoints,'radius':radius,'name':name,'geometry':int(index)})
        for index in range(model.ngeom):
            if model.geom(index).name.startswith('human_'):
                self.human.append(index)
        self.jp=np.zeros((3,model.nv));self.jr=np.zeros((3,model.nv))

    def world(self,with_velocity=True):
        env=self.env;model,data=env.model,env.data
        if with_velocity:
            mujoco.mj_jacSite(model,data,self.jp,self.jr,env.tip_id)
            jac=np.vstack([self.jp[:,:7],.35*self.jr[:,:7]])
            inverse=jac.T @ np.linalg.solve(jac @ jac.T+np.eye(6)*1e-5,np.eye(6)[:,:3])
            inverse*=env.spec.max_speed
        robots=[]
        for item in self.robot:
            body=item['body'];rotation=data.xmat[body].reshape(3,3)
            endpoints=item['points'] @ rotation.T+data.xpos[body]
            maps=[]
            for endpoint in endpoints:
                if with_velocity:
                    mujoco.mj_jac(model,data,self.jp,self.jr,endpoint,body)
                    maps.append(self.jp[:,:7] @ inverse)
                else:maps.append(np.zeros((3,3)))
            robots.append(Capsule(endpoints,item['radius'],np.asarray(maps)))
        humans=[]
        for index in self.human:
            rotation=data.geom_xmat[index].reshape(3,3)
            direction=rotation[:,2]*model.geom_size[index,1]
            endpoints=np.array([data.geom_xpos[index]-direction,data.geom_xpos[index]+direction])
            humans.append(Capsule(endpoints,float(model.geom_size[index,0])))
        return robots,humans

    def export(self,path):
        document={'robot':[{'body':item['body'],'points':item['points'].tolist(),
                            'radius':item['radius'],'name':item['name']} for item in self.robot],
                  'human':self.human,'minimum_distance':.04,'human_speed_bound':.25,
                  'endpoint_error_bound':.01,'prediction_seconds':.5,'control_seconds':.05}
        Path(path).write_text(json.dumps(document,indent=2)+'\n',encoding='utf-8')
        return document


class HumanMotion:
    def __init__(self,seed):
        rng=np.random.default_rng(seed+700000)
        self.kind=int(rng.integers(3));self.start=np.array([.55,.65,.15])
        self.target=np.array([rng.uniform(.42,.63),rng.uniform(.01,.11),rng.uniform(.07,.15)])
        self.delay=float(rng.uniform(.5,2.5))
        self.duration=float((np.linalg.norm(self.target-self.start)*np.pi/2+(.025*2*np.pi if self.kind==1 else 0))/.24)
        self.pause=[.2,1.,2.5][self.kind]
    def position(self,seconds):
        time=seconds-self.delay
        if time<0:return self.start.copy()
        if time<=self.duration:phase=time/self.duration
        elif time<=self.duration+self.pause:phase=1.
        elif time<=2*self.duration+self.pause:phase=1-(time-self.duration-self.pause)/self.duration
        else:phase=0.
        progress=(1-np.cos(np.pi*phase))/2
        position=self.start+(self.target-self.start)*progress
        if self.kind==1:position[0]+=.025*np.sin(2*np.pi*phase)
        return position
