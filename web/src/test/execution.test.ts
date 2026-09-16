import {expect,it} from "vitest";
import {ActionScheduler, StopReplanner, type ExecutionScheme} from "../execution";
import fixtures from "./execution-fixture.json";

for (const fixture of fixtures) it(`scheduler parity: ${fixture.scheme}`, () => {
  const scheduler = new ActionScheduler(fixture.scheme as ExecutionScheme, 8, 2);
  for (const frame of fixture.frames) {
    scheduler.advance(frame.tick);
    if (frame.chunk) {
      const ticket = scheduler.begin(frame.tick, frame.delay);
      ticket.weights.forEach((v,i) => expect(v).toBeCloseTo(frame.weights![i], 7));
      scheduler.complete(ticket, frame.chunk);
    }
    scheduler.action(frame.tick).forEach((v,i) => expect(v).toBeCloseTo(frame.action[i], 6));
  }
});

it("a sustained filtered stop discards pending and queued actions",()=>{
  const scheduler=new ActionScheduler("wait",8,4),replanner=new StopReplanner(.1);
  const stale=scheduler.begin(0,3);
  expect(replanner.observe([1,0,0],[0,0,0],scheduler,1)).toBe(false);
  expect(replanner.observe([1,0,0],[0,0,0],scheduler,2)).toBe(true);
  expect(scheduler.needsRequest(2)).toBe(true);
  expect(scheduler.complete(stale,Array.from({length:8},()=>[1,0,0]))).toBe(false);
  const fresh=scheduler.begin(2,0);
  expect(scheduler.complete(fresh,Array.from({length:8},()=>[0,1,0]))).toBe(true);
  expect(scheduler.action(2)).toEqual([0,1,0]);
});
