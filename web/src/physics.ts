import loadMujoco, {type MainModule,type MjModel,type MjData,type DoubleBuffer} from "@mujoco/mujoco";
import wasmUrl from "@mujoco/mujoco/mujoco.wasm?url";
import {observe,solve} from "./observation";

const base=import.meta.env.BASE_URL;
let modulePromise:Promise<MainModule>|undefined;
export interface ResetState {qpos:number[];qvel:number[];ctrl:number[];mocap:number[];goal:number[]}
const clamp=(x:number,a:number,b:number)=>Math.max(a,Math.min(b,x));
export class Physics {
  readonly model:MjModel;
  readonly data:MjData;
  readonly scratch:MjData;
  readonly jacp:DoubleBuffer;
  readonly jacr:DoubleBuffer;
  readonly tipId:number;
  readonly humanId:number;
  readonly goalId:number;
  readonly objectId:number;
  goal:number[]=[0.61,0,0.001];
  action:number[]=[0,0,0];
  steps=0;
  humanMotion:((seconds:number)=>number[])|undefined;
  humanTarget:number[]|undefined;
  resets:ResetState[]=[];
  constructor(readonly mj:MainModule,readonly task:"push"|"insert") {
    this.model=mj.MjModel.from_xml_path(`/assets/${task}.xml`);
    this.data=new mj.MjData(this.model);this.scratch=new mj.MjData(this.model);
    this.jacp=new mj.DoubleBuffer(this.model.nv*3);
    this.jacr=new mj.DoubleBuffer(this.model.nv*3);
    this.tipId=mj.mj_name2id(this.model,mj.mjtObj.mjOBJ_SITE.value,"tip");
    const body=(name:string)=>mj.mj_name2id(this.model,mj.mjtObj.mjOBJ_BODY.value,name);
    this.humanId=this.model.body_mocapid[body("human")];
    this.goalId=this.model.body_mocapid[body(task==="push"?"target":"fixture")];
    this.objectId=body(task==="push"?"object":"hand");
  }
  static async create(task:"push"|"insert",progress:(text:string)=>void):Promise<Physics> {
    progress("Loading the physics engine");
    modulePromise??=loadMujoco({locateFile:()=>wasmUrl}).catch(error=>{modulePromise=undefined;throw error;});
    const [mj,xml]=await Promise.all([modulePromise,fetch(`${base}assets/${task}.xml`).then(r=>{if(!r.ok)throw Error("Task unavailable");return r.text();})]);
    mj.FS.mkdirTree("/assets/robot",0o777);
    const doc=new DOMParser().parseFromString(xml,"text/xml");
    const meshes=Array.from(doc.querySelectorAll("mesh[file]")).map(n=>n.getAttribute("file")!);
    progress("Loading the arm");
    await Promise.all(meshes.map(async name=>{
      const response=await fetch(`${base}assets/robot/${name}`);
      if(!response.ok) throw new Error("The arm could not be loaded. Try reloading the page.");
      mj.FS.writeFile(`/assets/robot/${name}`,new Uint8Array(await response.arrayBuffer()));
    }));
    mj.FS.writeFile(`/assets/${task}.xml`,xml);
    const physics=new Physics(mj,task);
    try{
      physics.resets=await fetch(`${base}assets/${task}-starts.json`).then(r=>{if(!r.ok)throw Error("Starts unavailable");return r.json();});
      physics.reset();return physics;
    }catch(error){physics.dispose();throw error;}
  }
  get tip():number[]{return Array.from(this.data.site_xpos.slice(this.tipId*3,this.tipId*3+3));}
  get object():number[]{return this.task==="push"?Array.from(this.data.xpos.slice(this.objectId*3,this.objectId*3+3)):this.tip;}
  get yaw():number {
    if(this.task!=="push") return 0;
    const q=this.data.xquat.slice(this.objectId*4,this.objectId*4+4);
    return Math.atan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]*q[2]+q[3]*q[3]));
  }
  observation():Float32Array {
    return observe({tip:this.tip,object:this.object,goal:this.goal,yaw:this.yaw,
      joints:Array.from(this.data.qpos.slice(0,7)),velocities:Array.from(this.data.qvel.slice(0,7)),action:this.action});
  }
  reset(index=0):void {
    const state=this.resets[index%this.resets.length];
    this.mj.mj_resetData(this.model,this.data);
    this.data.qpos.set(state.qpos);this.data.qvel.set(state.qvel);this.data.ctrl.set(state.ctrl);
    this.data.mocap_pos.set(state.mocap);this.goal=[...state.goal];this.steps=0;this.action=[0,0,0];this.humanTarget=undefined;
    this.mj.mj_forward(this.model,this.data);
  }
  inverse(target:number[]):number[] {
    const {model,scratch,mj}=this;
    scratch.qpos.set(this.data.qpos);
    for(let iteration=0;iteration<12;iteration++) {
      mj.mj_kinematics(model,scratch);mj.mj_comPos(model,scratch);
      const offset=this.tipId*3;const rot=scratch.site_xmat.slice(this.tipId*9,this.tipId*9+9);
      const rotation=[(rot[7]-rot[5])/2,(rot[6]+rot[2])/2,(-rot[3]-rot[1])/2];
      const error=[...target.map((v,i)=>v-scratch.site_xpos[offset+i]),...rotation.map(v=>v*.35)];
      if(Math.hypot(...error)<1e-5) break;
      mj.mj_jacSite(model,scratch,this.jacp,this.jacr,this.tipId);
      const jp=this.jacp.GetView(),jr=this.jacr.GetView();
      const jac=Array.from({length:6},(_,i)=>Array.from({length:7},(_,j)=>(i<3?jp[i*model.nv+j]:jr[(i-3)*model.nv+j]*.35)));
      const normal=Array.from({length:6},(_,i)=>Array.from({length:6},(_,j)=>jac[i].reduce((v,x,k)=>v+x*jac[j][k],0)+(i===j?1e-5:0)));
      const solution=solve(normal,error);
      for(let j=0;j<7;j++) {
        const delta=jac.reduce((value,row,i)=>value+row[j]*solution[i],0);
        scratch.qpos[j]=clamp(scratch.qpos[j]+clamp(delta,-.12,.12),model.jnt_range[j*2]+.005,model.jnt_range[j*2+1]-.005);
      }
    }
    return Array.from(scratch.qpos.slice(0,7));
  }
  step(action:number[]):void {
    this.action=action.map(v=>clamp(v,-1,1));
    const tip=this.tip,lower=[.22,-.28,.003],upper=[.74,.28,.4];
    const target=tip.map((v,i)=>clamp(v+this.action[i]*.15*.05,lower[i],upper[i]));
    this.data.ctrl.set(this.inverse(target),0);this.data.ctrl[7]=0;
    for(let k=0;k<25;k++) {
      const desired=this.humanTarget??this.humanMotion?.(this.steps*.05+(k+1)*.002);
      if(desired){
        const offset=this.humanId*3;
        const difference=desired.map((x,i)=>x-this.data.mocap_pos[offset+i]);
        const scale=Math.min(1,.25*.002/Math.max(Math.hypot(...difference),1e-12));
        difference.forEach((x,i)=>{this.data.mocap_pos[offset+i]+=x*scale;});
      }
      for(let j=0;j<7;j++) this.data.qfrc_applied[j]=this.data.qfrc_bias[j];
      this.mj.mj_step(this.model,this.data);
    }
    this.steps++;
  }
  success():boolean {
    if(this.task==="push") return Math.hypot(this.object[0]-this.goal[0],this.object[1]-this.goal[1])<=.02 && Math.abs(this.yaw)<=Math.PI/18;
    const tip=this.tip;const tilt=Math.acos(clamp(-this.data.site_xmat[this.tipId*9+8],-1,1));
    return Math.hypot(tip[0]-this.goal[0],tip[1]-this.goal[1])<=.0015 && this.goal[2]-tip[2]>=.03 && tip[2]>=0 && tilt<=.04;
  }
  move(kind:string,x:number,y:number):void {
    if(kind==="human") {
      this.humanTarget=[clamp(x,.15,.8),clamp(y,-.2,.7),this.data.mocap_pos[this.humanId*3+2]];
    } else if(this.task==="push") {
      this.data.qpos[9]=clamp(x,.3,.72);this.data.qpos[10]=clamp(y,-.2,.2);
      this.data.qvel.fill(0,9);
    } else {
      this.goal[0]=clamp(x,.35,.7);this.goal[1]=clamp(y,-.18,.18);
      this.data.mocap_pos[this.goalId*3]=this.goal[0];this.data.mocap_pos[this.goalId*3+1]=this.goal[1];
    }
    this.mj.mj_forward(this.model,this.data);
  }
  dispose():void {this.jacp.delete();this.jacr.delete();this.scratch.delete();this.data.delete();this.model.delete();}
}
