import {readFileSync,readdirSync} from "node:fs";
import {resolve} from "node:path";
import {it,expect,beforeAll} from "vitest";
import loadMujoco,{type MainModule} from "@mujoco/mujoco";
import {Physics} from "../physics";
import {SeparationFilter,constraints,project,scaleCommand,humanPosition,type SafetyGeometry} from "../safety";
import fixture from "./safety-fixture.json";
let mj:MainModule;
beforeAll(async()=>{
  mj=await loadMujoco({wasmBinary:readFileSync(resolve("node_modules/@mujoco/mujoco/mujoco.wasm"))});
  mj.FS.mkdirTree("/assets/robot",0o777);
  for(const name of readdirSync("../assets/robot"))if(name.endsWith(".stl")||name.endsWith(".obj"))mj.FS.writeFile(`/assets/robot/${name}`,readFileSync(`../assets/robot/${name}`));
  for(const task of ["push","insert"])mj.FS.writeFile(`/assets/${task}.xml`,readFileSync(`../assets/${task}.xml`));
});
it("capsule coordinates, endpoint Jacobians and constraints match native physics",()=>{
  for(const item of fixture.cases){
    const physics=new Physics(mj,item.task as "push"|"insert");physics.resets=[item.start];physics.reset();
    const geometry=JSON.parse(readFileSync(`public/assets/${item.task}-safety.json`,"utf8")) as SafetyGeometry;
    const filter=new SeparationFilter(physics,geometry);const {robot,human}=filter.world();
    for(let i=0;i<robot.length;i++){
      const actual=[...robot[i].points.flat(),...robot[i].maps.flat(2)];
      const expected=[...item.robot[i].points.flat(),...item.robot[i].maps.flat(2)];
      expect(Math.max(...actual.map((x,j)=>Math.abs(x-expected[j])))).toBeLessThan(1e-7);
    }
    const result=constraints(robot,human,geometry);
    expect(result.distance).toBeCloseTo(item.distance,8);
    expect(result.bound.length).toBe(item.bound.length);
    expect(Math.max(0,...result.bound.map((x,i)=>Math.abs(x-item.bound[i])))).toBeLessThan(1e-7);
    physics.dispose();
  }
});
it("browser projection matches the independent OSQP solutions",()=>{
  for(const item of fixture.projections){
    const result=project(item.nominal,item.matrix,item.bound);expect(result.feasible).toBe(item.feasible);
    expect(Math.max(...result.command.map((x,i)=>Math.abs(x-item.command[i])))).toBeLessThan(2e-5);
  }
});
it("scripted human paths match their native coordinates",()=>{
  for(const item of fixture.motion)for(const row of item.positions){
    const result=humanPosition(item.parameters,row.seconds);
    expect(Math.max(...result.map((x,i)=>Math.abs(x-row.point[i])))).toBeLessThan(1e-12);
  }
});

it("scalar braking preserves direction and returns the largest feasible speed",()=>{
  expect(scaleCommand([1,.5,0],[[-1,0,0]],[-.3])).toEqual({command:[.3,.15,0],feasible:true});
  expect(scaleCommand([1,0,0],[[1,0,0],[-1,0,0]],[.7,-.3])).toEqual({command:[0,0,0],feasible:false});
  expect(scaleCommand([0,0,0],[[0,1,0]],[.01])).toEqual({command:[0,0,0],feasible:false});
  expect(scaleCommand([.2,-.1,.4],[],[])).toEqual({command:[.2,-.1,.4],feasible:true});
});

it("scalar bounds and emergency behavior match the native filter",()=>{
  for(const item of fixture.scalar){
    const result=scaleCommand(item.nominal,item.matrix,item.bound);
    expect(result.feasible).toBe(item.feasible);
    expect(Math.max(...result.command.map((x,i)=>Math.abs(x-item.command[i])))).toBeLessThan(1e-9);
  }
  expect(fixture.path_cases.some(item=>item.emergency)).toBe(true);
  expect(fixture.path_cases.some(item=>!item.emergency)).toBe(true);
  for(const item of fixture.path_cases){
    const physics=new Physics(mj,item.task as "push"|"insert");physics.resets=[item.start];physics.reset();
    const geometry=JSON.parse(readFileSync(`public/assets/${item.task}-safety.json`,"utf8")) as SafetyGeometry;
    const result=new SeparationFilter(physics,geometry).apply(item.nominal,"Path");
    expect(result.emergency).toBe(item.emergency);expect(result.feasible).toBe(item.feasible);
    expect(result.distance).toBeCloseTo(item.distance,8);
    expect(Math.max(...result.command.map((x,i)=>Math.abs(x-item.command[i])))).toBeLessThan(2e-5);
    physics.dispose();
  }
});
