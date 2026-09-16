import {describe,it,expect} from "vitest";
import {PerspectiveCamera,Vector3} from "three";
import {Physics} from "../physics";
import {cameraFrame,taskProgress,canShowDoubt,guideDismissed,dismissGuide,VisibleRates} from "../legibility";

function state(task:"push"|"insert",position:number[],goal:number[],yaw=0,tilt=0):Physics{
  const value=Object.create(Physics.prototype) as Physics;
  const rotation=[1,0,0,0,1,0,0,0,-Math.cos(tilt)];
  Object.defineProperties(value,{task:{value:task},object:{value:position},tip:{value:position},goal:{value:goal},yaw:{value:yaw},tipId:{value:0},data:{value:{site_xmat:rotation}}});
  return value;
}

describe("workspace presentation",()=>{
  for(const task of ["push","insert"] as const)it(`frames ${task} goal and tool at laptop aspect ratios`,()=>{
    for(const aspect of [1.25,1.7,2.2]){
      const frame=cameraFrame(task,aspect);const camera=new PerspectiveCamera(frame.fov,aspect,.01,20);
      camera.position.set(...frame.position);camera.up.set(...frame.up);camera.lookAt(new Vector3(...frame.target));camera.updateMatrixWorld();
      for(const point of [[.47,0,.015],[.61,-.024,.001],[.52,0,.05],[.42,0,.20]]){
        const screen=new Vector3(...point as [number,number,number]).project(camera);
        expect(Math.abs(screen.x)).toBeLessThan(.8);expect(Math.abs(screen.y)).toBeLessThan(.8);
      }
      const left=new Vector3(.61,-.065,.002).project(camera),right=new Vector3(.61,.065,.002).project(camera);
      expect(left.distanceTo(right)).toBeGreaterThan(.15);
    }
    const top=cameraFrame(task,1.5,true);
    expect(top.position[0]).toBe(top.target[0]);expect(top.position[1]).toBe(top.target[1]);expect(top.position[2]).toBeGreaterThan(top.target[2]);
    const camera=new PerspectiveCamera(top.fov,1.5,.01,20);camera.position.set(...top.position);camera.up.set(...top.up);camera.lookAt(new Vector3(...top.target));camera.updateMatrixWorld();
    const goal=new Vector3(.61,0,.001).project(camera);expect(Math.abs(goal.x)).toBeLessThan(.4);expect(Math.abs(goal.y)).toBeLessThan(.2);
  });
  it("uses a distinct framing for each task",()=>expect(cameraFrame("push",1.5)).not.toEqual(cameraFrame("insert",1.5)));
  it("reports push distance and rotation from the actual success rule",()=>{
    const goal=[.6,0,.001];
    const progress=taskProgress(state("push",[.538,0,.015],goal,14*Math.PI/180));
    expect(progress.text).toBe("Block 6.2 cm and 14° from target");expect(progress.done).toBe(false);
    expect(taskProgress(state("push",[.581,0,.015],goal,9.9*Math.PI/180)).done).toBe(true);
    expect(taskProgress(state("push",[.579,0,.015],goal,0)).done).toBe(false);
    expect(taskProgress(state("push",[.6,0,.015],goal,10.1*Math.PI/180)).done).toBe(false);
  });
  it("keeps insertion depth, lateral tolerance and tilt in the existing success decision",()=>{
    const goal=[.52,0,.05];
    expect(taskProgress(state("insert",[.523,0,.038],goal)).text).toBe("Peg tip 3 mm from the hole, 1.2 cm deep");
    expect(taskProgress(state("insert",[.52,0,.08],goal)).text).toContain("3.0 cm above it");
    expect(taskProgress(state("insert",[.5214,0,.019],goal,0,.039)).done).toBe(true);
    for(const [position,tilt] of [[[.5216,0,.019],0],[[.52,0,.021],0],[[.52,0,-.001],0],[[.52,0,.019],.041]] as [number[],number][])
      expect(taskProgress(state("insert",position,goal,0,tilt)).done).toBe(false);
  });
  it("does not offer an unavailable on-scene doubt readout",()=>{
    for(const policy of ["bc","act","flow-long","student","practiced"])expect(canShowDoubt(policy,true)).toBe(false);
    expect(canShowDoubt("flow",false)).toBe(false);expect(canShowDoubt("flow",true)).toBe(true);
  });
  it("remembers guide dismissal and tolerates blocked storage",()=>{
    const values=new Map<string,string>();const storage={getItem:(key:string)=>values.get(key)??null,setItem:(key:string,value:string)=>{values.set(key,value);}};
    expect(guideDismissed(storage)).toBe(false);dismissGuide(storage);expect(guideDismissed(storage)).toBe(true);
    const blocked={getItem:()=>{throw Error("blocked");},setItem:()=>{throw Error("blocked");}};
    expect(guideDismissed(blocked)).toBe(false);expect(()=>dismissGuide(blocked)).not.toThrow();
  });
});

describe("visible running rates",()=>{
  it("requires four measured seconds and clears the warning when hidden",()=>{
    const rates=new VisibleRates();rates.reset(0,0,0);
    for(let second=1;second<=3;second++){rates.sample(second*1000,second*10,second*20,true);expect(rates.slow).toBe(false);}
    rates.sample(4000,40,80,true);expect(rates.slow).toBe(true);
    rates.visibility(false,4000,40,80);rates.sample(64000,40,80,true);expect(rates.slow).toBe(false);
    rates.visibility(true,64000,40,80);rates.sample(65000,60,140,true);
    expect(rates.rate).toBe(20);expect(rates.frames).toBe(60);expect(rates.slow).toBe(false);
  });
  it("does not count a paused or finished episode as a slow device",()=>{
    const rates=new VisibleRates();rates.reset(0,0,0);
    rates.sample(10000,0,600,false);expect(rates.slow).toBe(false);expect(rates.frames).toBe(60);expect(rates.rate).toBe(0);
    rates.sample(11000,20,660,true);expect(rates.rate).toBe(20);expect(rates.slow).toBe(false);
  });
});
