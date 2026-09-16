import type {Physics} from "./physics";
const clamp=(x:number,lower:number,upper:number)=>Math.max(lower,Math.min(upper,x));

export class ScriptedHelper {
  private phase=0;
  constructor(readonly physics:Physics){}
  action():number[]{
    const p=this.physics,tip=p.tip,object=p.object,goal=p.goal;
    let target:number[];
    if(p.task==="insert"){
      if(this.phase===0){target=[goal[0],goal[1]+.03,goal[2]+.08];if(Math.hypot(...target.map((x,i)=>x-tip[i]))<.008)this.phase=1;}
      else if(this.phase===1){target=[goal[0],goal[1],goal[2]+.07];if(Math.hypot(tip[0]-goal[0],tip[1]-goal[1])<.0006)this.phase=2;}
      else target=[goal[0],goal[1],.012];
    }else{
      const yaw=p.yaw,d=[Math.cos(yaw),Math.sin(yaw)],n=[-d[1],d[0]];
      let heading=clamp(Math.atan2(goal[1]-object[1],Math.max(goal[0]-object[0],.05)),-.4,.4);
      if(Math.hypot(goal[0]-object[0],goal[1]-object[1])<.028)heading=0;
      const steering=yaw-heading;
      if(this.phase===0)target=[object[0]-d[0]*.11+n[0]*.09,object[1]-d[1]*.11+n[1]*.09,.07];
      else if(this.phase===1)target=[object[0]-d[0]*.085,object[1]-d[1]*.085,.07];
      else if(this.phase===2)target=[object[0]-d[0]*.085,object[1]-d[1]*.085,.008];
      else{
        const advance=.024/(1+15*Math.abs(steering)),turn=clamp(steering*.06,-.014,.014);
        target=[object[0]-d[0]*(.067-advance)+n[0]*turn,object[1]-d[1]*(.067-advance)+n[1]*turn,.008];
      }
      if(this.phase<3&&Math.hypot(...target.map((x,i)=>x-tip[i]))<[.015,.008,.004][this.phase])this.phase++;
    }
    const command=target.map((x,i)=>(x-tip[i])/.0075),magnitude=Math.hypot(...command);
    if(magnitude>.9)for(let i=0;i<3;i++)command[i]*=.9/magnitude;
    if(p.task==="insert"&&this.phase===2)command[2]=Math.max(command[2],-.25);
    return command.map(x=>clamp(x,-1,1));
  }
}
