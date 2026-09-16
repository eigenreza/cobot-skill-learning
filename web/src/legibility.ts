import type {Physics} from "./physics";

export type SceneTask="push"|"insert";
export function cameraFrame(task:SceneTask,aspect:number,top=false){
  const target:[number,number,number]=task==="push"?[.40,.17,.15]:[.45,.13,.17];
  const position:[number,number,number]=task==="push"?[.80,-.80,1.08]:[.80,-.66,1.03];
  if(top){target.splice(0,3,task==="push"?.46:.48,.03,0);position.splice(0,3,target[0],target[1],2.5);}
  const fov=top?16:task==="push"?36:34;
  return {position,target,up:(top?[0,1,0]:[0,0,1]) as [number,number,number],
    fov:2*Math.atan(Math.tan(fov*Math.PI/360)/Math.min(1,Math.max(.5,aspect)/1.15))*180/Math.PI};
}

export function taskProgress(physics:Pick<Physics,"task"|"object"|"goal"|"yaw"|"tip"|"success">){
  const done=physics.success();
  if(physics.task==="push"){
    const centimetres=Math.hypot(physics.object[0]-physics.goal[0],physics.object[1]-physics.goal[1])*100;
    const degrees=Math.abs(physics.yaw)*180/Math.PI;
    return {done,text:`${done?"Done · ":""}Block ${centimetres.toFixed(1)} cm and ${degrees.toFixed(0)}° from target`,
      detail:"Goal: within 2 cm and 10°",distance:centimetres,angle:degrees,depth:0};
  }
  const millimetres=Math.hypot(physics.tip[0]-physics.goal[0],physics.tip[1]-physics.goal[1])*1000;
  const depth=(physics.goal[2]-physics.tip[2])*100;
  return {done,text:`${done?"Done · ":""}Peg tip ${millimetres.toFixed(0)} mm from the hole, ${Math.abs(depth).toFixed(1)} cm ${depth>=0?"deep":"above it"}`,
    detail:"Goal: centered, upright and 3 cm deep",distance:millimetres,angle:0,depth};
}

export const statusIcons:Record<string,string>={Working:"▶",Unsure:"?","Slowing for person":"↘","Stopped for person":"Ⅱ","Emergency separation":"!","Asking for help":"!",Done:"✓",Failed:"×",Paused:"Ⅱ","Loading policy":"…",Loading:"…"};
export const canShowDoubt=(policy:string,loaded:boolean)=>policy==="flow"&&loaded;
const guideKey="cobot-scene-guide-dismissed";
export function guideDismissed(storage:Pick<Storage,"getItem">|undefined){try{return storage?.getItem(guideKey)==="1";}catch{return false;}}
export function dismissGuide(storage:Pick<Storage,"setItem">|undefined){try{storage?.setItem(guideKey,"1");}catch{/* The guide still closes for this visit. */}}
export function browserStorage(){try{return window.localStorage;}catch{return undefined;}}

/** Count only uninterrupted, visible running time; resume starts a fresh window. */
export class VisibleRates {
  rate=0;frames=0;slow=false;
  private at=0;private steps=0;private drawn=0;private slowMilliseconds=0;
  visible=true;
  reset(now:number,steps:number,frames:number){this.at=now;this.steps=steps;this.drawn=frames;this.slowMilliseconds=0;this.rate=0;this.frames=0;this.slow=false;}
  visibility(visible:boolean,now:number,steps:number,frames:number){this.visible=visible;this.reset(now,steps,frames);}
  sample(now:number,steps:number,frames:number,running:boolean){
    if(!this.visible){this.reset(now,steps,frames);return;}
    if(!running){this.rate=0;this.slowMilliseconds=0;this.slow=false;}
    const elapsed=now-this.at;
    if(elapsed<1000)return;
    this.rate=running?(steps-this.steps)*1000/elapsed:0;this.frames=(frames-this.drawn)*1000/elapsed;
    this.slowMilliseconds=running&&this.rate<16?this.slowMilliseconds+elapsed:0;
    this.slow=this.slowMilliseconds>=4000;
    this.at=now;this.steps=steps;this.drawn=frames;
  }
}
