import {describe,it,expect} from "vitest";
import {normalizeQuery} from "../query";
describe("shared workspace addresses",()=>{
 it("drops unsupported selections while retaining unrelated address options",()=>{
  const value=normalizeQuery("view=speed&speed=unknown&task=bad&policy=missing&measure=bad&filter=bad&experiment=missing&backend=wasm");
  expect(value.get("view")).toBe("speed");expect(value.get("backend")).toBe("wasm");
  for(const key of ["speed","task","policy","measure","filter","experiment"])expect(value.has(key)).toBe(false);
 });
 it("never advertises real-time chunking with a policy that cannot run it",()=>{
  expect(normalizeQuery("execution=rtc").get("execution")).toBe("wait");
  expect(normalizeQuery("policy=act&execution=rtc").get("execution")).toBe("wait");
  expect(normalizeQuery("policy=flow-long&execution=rtc").get("execution")).toBe("rtc");
  expect(normalizeQuery("task=insert&execution=rtc").get("execution")).toBe("rtc");
 });
 it("keeps delays finite, in range and on the slider steps",()=>{
  for(const [input,output] of [["NaN","0"],["Infinity","0"],["-50","0"],["999","300"],["38","50"]])expect(normalizeQuery("delay="+input).get("delay")).toBe(output);
 });
 it("retains explicit paused and disabled settings",()=>{
  const value=normalizeQuery("play=0&monitor=0&doubt=0&paths=bad&safety=Barrier&experiment=separation");
  expect(value.get("experiment")).toBe("separation");expect(value.get("play")).toBe("0");expect(value.get("monitor")).toBe("0");expect(value.get("doubt")).toBe("0");expect(value.has("paths")).toBe(false);expect(value.get("safety")).toBe("Barrier");
 });
});
