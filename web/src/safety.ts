import type {Physics} from "./physics";
import {solve} from "./observation";

export interface Capsule {points:number[][];radius:number;maps:number[][][]}
export interface SafetyGeometry {robot:{body:number;points:number[][];radius:number;name:string}[];human:number[];
  minimum_distance:number;human_speed_bound:number;endpoint_error_bound:number;prediction_seconds:number;control_seconds:number;path_prediction_seconds?:number;path_stop_seconds?:number;path_critical_distance?:number}
export type SafetyMode="Off"|"Classic"|"Barrier"|"Path";
const dot=(a:number[],b:number[])=>a.reduce((v,x,i)=>v+x*b[i],0);
const sub=(a:number[],b:number[])=>a.map((v,i)=>v-b[i]);
const clamp=(x:number,a=0,b=1)=>Math.max(a,Math.min(b,x));
export function closest(a:number[],b:number[],c:number[],d:number[]):number[][] {
  const u=sub(b,a),v=sub(d,c),w=sub(a,c);
  const aa=dot(u,u),bb=dot(u,v),cc=dot(v,v),dd=dot(u,w),ee=dot(v,w);
  let s=0,t=0;
  if(aa<1e-15&&cc<1e-15)return [[...a],[...c]];
  if(aa<1e-15)t=clamp(ee/cc);
  else if(cc<1e-15)s=clamp(-dd/aa);
  else {
    const denominator=aa*cc-bb*bb;
    s=denominator>1e-15?clamp((bb*ee-cc*dd)/denominator):0;t=(bb*s+ee)/cc;
    if(t<0){s=clamp(-dd/aa);t=0;}else if(t>1){s=clamp((bb-dd)/aa);t=1;}
  }
  return [a.map((x,i)=>x+s*u[i]),c.map((x,i)=>x+t*v[i])];
}
export function constraints(robot:Capsule[],human:Capsule[],settings:SafetyGeometry) {
  const matrix:number[][]=[],bound:number[]=[];let distance=Infinity;
  const horizon=Math.max(settings.control_seconds,settings.prediction_seconds);
  for(const first of robot)for(const second of human){
    const [a,b]=closest(first.points[0],first.points[1],second.points[0],second.points[1]);
    const difference=sub(a,b),length=Math.hypot(...difference);
    distance=Math.min(distance,length-first.radius-second.radius);
    if(length<1e-12){matrix.push([0,0,0]);bound.push(1);continue;}
    const normal=difference.map(x=>x/length);
    const required=first.radius+second.radius+settings.minimum_distance+settings.endpoint_error_bound;
    const projection=Math.max(...second.points.map(point=>dot(point,normal)));
    first.points.forEach((point,index)=>{
      const row=[0,1,2].map(j=>horizon*normal.reduce((value,x,i)=>value+x*first.maps[index][i][j],0));
      const value=required+horizon*settings.human_speed_bound-(dot(point,normal)-projection);
      if(value> -row.reduce((total,x)=>total+Math.abs(x),0)){matrix.push(row);bound.push(value);}
    });
  }
  return {matrix,bound,distance};
}
export function project(nominal:number[],matrix:number[][],bound:number[]) {
  const rows=[...matrix,[1,0,0],[0,1,0],[0,0,1],[-1,0,0],[0,-1,0],[0,0,-1]];
  const limits=[...bound,-1,-1,-1,-1,-1,-1];
  const normalized:number[][]=[],bounds:number[]=[];
  for(let i=0;i<rows.length;i++){
    if(limits[i]>rows[i].reduce((v,x)=>v+Math.abs(x),0)+1e-10)return {command:[0,0,0],feasible:false};
    const norm=Math.hypot(...rows[i]);
    if(norm>1e-12){normalized.push(rows[i].map(x=>x/norm));bounds.push(limits[i]/norm);}
  }
  const command=[...nominal],multipliers=new Float64Array(bounds.length);
  if(normalized.every((row,i)=>dot(row,command)>=bounds[i]))return {command,feasible:true};
  for(let iteration=0;iteration<2000;iteration++){
    let largest=0;
    for(let i=0;i<bounds.length;i++){
      const value=Math.max(0,multipliers[i]+bounds[i]-dot(normalized[i],command));
      const change=value-multipliers[i];multipliers[i]=value;largest=Math.max(largest,Math.abs(change));
      for(let j=0;j<3;j++)command[j]+=change*normalized[i][j];
    }
    if(largest<1e-9&&normalized.every((row,i)=>dot(row,command)-bounds[i]>=-1e-9))return {command,feasible:true};
  }
  const selected=normalized.map((_,i)=>i).sort((a,b)=>multipliers[b]-multipliers[a]).slice(0,Math.min(24,bounds.length));
  function activeSolution(indices:number[]):number[]|undefined {
    const rows=indices.map(i=>normalized[i]);
    let coefficients:number[];
    try{coefficients=solve(rows.map(a=>rows.map(b=>dot(a,b))),indices.map((i,k)=>bounds[i]+1e-8-dot(rows[k],nominal)));}
    catch{return;}
    if(coefficients.some(x=>x< -1e-9))return;
    const result=nominal.map((x,j)=>x+coefficients.reduce((value,a,k)=>value+a*rows[k][j],0));
    if(normalized.every((row,i)=>dot(row,result)-bounds[i]>=-1e-9))return result;
  }
  for(let a=0;a<selected.length;a++){
    let result=activeSolution([selected[a]]);if(result)return {command:result,feasible:true};
    for(let b=a+1;b<selected.length;b++){
      result=activeSolution([selected[a],selected[b]]);if(result)return {command:result,feasible:true};
      for(let c=b+1;c<selected.length;c++){
        result=activeSolution([selected[a],selected[b],selected[c]]);if(result)return {command:result,feasible:true};
      }
    }
  }
  return {command:[0,0,0],feasible:false};
}
export function scaleCommand(nominal:number[],matrix:number[][],bound:number[]){
  if(nominal.length!==3||matrix.length!==bound.length||matrix.some(row=>row.length!==3)||[...nominal,...matrix.flat(),...bound].some(x=>!Number.isFinite(x)))throw new Error("Separation constraints have invalid values.");
  let lower=0,upper=1;
  for(let i=0;i<matrix.length;i++){
    const coefficient=dot(matrix[i],nominal),required=bound[i];
    if(Math.abs(coefficient)<=1e-15){if(required>1e-10)return {command:[0,0,0],feasible:false};}
    else if(coefficient>0)lower=Math.max(lower,required/coefficient);
    else upper=Math.min(upper,required/coefficient);
  }
  if(lower>upper+1e-10||upper< -1e-10||lower>1+1e-10)return {command:[0,0,0],feasible:false};
  const command=nominal.map(x=>x*clamp(upper));
  const feasible=matrix.every((row,i)=>dot(row,command)>=bound[i]-1e-10);
  return {command:feasible?command:[0,0,0],feasible};
}
export class SeparationFilter {
  constructor(readonly physics:Physics,readonly geometry:SafetyGeometry){}
  world(withVelocity=true):{robot:Capsule[];human:Capsule[]} {
    const p=this.physics,{model,data,mj}=p;
    let inverse=Array.from({length:7},()=>[0,0,0]);
    if(withVelocity){
      mj.mj_jacSite(model,data,p.jacp,p.jacr,p.tipId);
      const jp=p.jacp.GetView(),jr=p.jacr.GetView();
      const jac=Array.from({length:6},(_,i)=>Array.from({length:7},(_,j)=>(i<3?jp[i*model.nv+j]:.35*jr[(i-3)*model.nv+j])));
      const normal=jac.map((row,i)=>jac.map((other,j)=>dot(row,other)+(i===j?1e-5:0)));
      const solved=[0,1,2].map(axis=>solve(normal,[0,1,2,3,4,5].map(i=>i===axis?1:0)));
      inverse=inverse.map((_,joint)=>solved.map(vector=>.15*jac.reduce((value,row,i)=>value+row[joint]*vector[i],0)));
    }
    const robot=this.geometry.robot.map(item=>{
      const rotation=Array.from(data.xmat.slice(item.body*9,item.body*9+9)) as number[];
      const points=item.points.map(point=>[0,1,2].map(i=>data.xpos[item.body*3+i]+dot(rotation.slice(i*3,i*3+3),point)));
      const maps=points.map(point=>{
        if(!withVelocity)return [[0,0,0],[0,0,0],[0,0,0]];
        mj.mj_jac(model,data,p.jacp,p.jacr,point,item.body);
        const jp=p.jacp.GetView();
        return [0,1,2].map(i=>[0,1,2].map(j=>inverse.reduce((v,row,k)=>v+jp[i*model.nv+k]*row[j],0)));
      });
      return {points,radius:item.radius,maps};
    });
    const human=this.geometry.human.map(index=>{
      const center=Array.from(data.geom_xpos.slice(index*3,index*3+3)) as number[];
      const axis=[0,1,2].map(i=>data.geom_xmat[index*9+i*3+2]*model.geom_size[index*3+1]);
      return {points:[center.map((x,i)=>x-axis[i]),center.map((x,i)=>x+axis[i])],radius:model.geom_size[index*3],maps:[]};
    });
    return {robot,human};
  }
  apply(nominal:number[],mode:SafetyMode){
    const {robot,human}=this.world(mode==="Barrier"||mode==="Path"),settings=mode==="Path"?{...this.geometry,prediction_seconds:this.geometry.path_prediction_seconds??this.geometry.prediction_seconds}:this.geometry;
    const {matrix,bound,distance}=constraints(robot,human,settings);
    const desired=nominal.map(v=>clamp(v,-1,1));let command=desired,feasible=true,emergency=false;
    if(mode==="Classic"){
      const scale=clamp((distance-settings.minimum_distance-settings.control_seconds*settings.human_speed_bound-settings.endpoint_error_bound)/.15);
      command=desired.map(x=>x*scale);
    }else if(mode==="Barrier")({command,feasible}=project(desired,matrix,bound));
    else if(mode==="Path"){
      emergency=distance<(settings.path_critical_distance??.01);
      ({command,feasible}=emergency?project(desired,matrix,bound):scaleCommand(desired,matrix,bound));
    }
    return {command,feasible,emergency,distance,speed:Math.hypot(...command)*.15,
      scale:Math.hypot(...command)/Math.max(Math.hypot(...desired),1e-12),violation:distance<settings.minimum_distance};
  }
}
export interface HumanPath {start:number[];target:number[];delay:number;duration:number;pause:number;kind:number}
export function humanPosition(path:HumanPath,seconds:number):number[]{
  const time=seconds-path.delay;let phase=0;
  if(time>=0&&time<=path.duration)phase=time/path.duration;
  else if(time>path.duration&&time<=path.duration+path.pause)phase=1;
  else if(time>path.duration+path.pause&&time<=2*path.duration+path.pause)phase=1-(time-path.duration-path.pause)/path.duration;
  const progress=(1-Math.cos(Math.PI*phase))/2;
  const position=path.start.map((x,i)=>x+(path.target[i]-x)*progress);
  if(path.kind===1)position[0]+=.025*Math.sin(2*Math.PI*phase);
  return position;
}
