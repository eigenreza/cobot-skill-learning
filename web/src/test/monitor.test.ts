import {describe,it,expect} from "vitest";
import {RollingMonitor,actionSpread} from "../monitor";
describe("successful-rollout monitor",()=>{
  it("requires both smoothed scores above their thresholds",()=>{
    const monitor=new RollingMonitor([2,3],2);
    expect(monitor.update(4,1).alarm).toBe(false);
    expect(monitor.update(4,7).alarm).toBe(true);
    monitor.reset();expect(monitor.update(0,0).score).toBe(0);
  });
  it("uses either signal when the calibration specifies that rule",()=>{
    const monitor=new RollingMonitor([2,4],1,"either");
    expect(monitor.update(3,0).alarm).toBe(true);
    expect(monitor.update(0,5).alarm).toBe(true);
    monitor.reset();expect(monitor.update(1,3).alarm).toBe(false);
  });
  it("measures population action variance",()=>{
    expect(actionSpread([[[1,2,3]],[[3,4,5]]])).toBe(1);
    expect(actionSpread([[[1,2,3]],[[1,2,3]]])).toBe(0);
  });
});
