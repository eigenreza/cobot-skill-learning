import {expect,it} from "vitest";
import {timingIntervals} from "../browser-timing";
it("gives exact intervals for constant durations",()=>{
 const result=timingIntervals(Array(1000).fill(2.5));
 expect(result.p50).toEqual({value:2.5,low:2.5,high:2.5});
 expect(result.p99).toEqual(result.p50);expect(result.maximum).toBe(2.5);
});
it("requires enough calls for a timing comparison",()=>{expect(()=>timingIntervals([1,2])).toThrow();});
