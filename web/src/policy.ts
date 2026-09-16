import type {InferenceTicket} from "./execution";
import type * as ort from "onnxruntime-web";
type Runtime=typeof import("onnxruntime-web");
let graphics:Promise<boolean>|undefined;
async function hasGraphics():Promise<boolean>{
  if(new URLSearchParams(location.search).get("backend")==="wasm")return false;
  const gpu=(navigator as Navigator & {gpu?:{requestAdapter:()=>Promise<unknown>}}).gpu;
  graphics??=gpu?gpu.requestAdapter().then(value=>!!value).catch(()=>false):Promise.resolve(false);
  return graphics;
}
export class BrowserPolicy {
  milliseconds=0;
  private queue:Promise<void>=Promise.resolve();
  readonly horizon:number;
  constructor(readonly engine:ort.InferenceSession,readonly backend:string,readonly api:Runtime){
    const noise=engine.inputMetadata.find(value=>value.name==="noise");
    this.horizon=noise?.isTensor&&typeof noise.shape[1]==="number"?noise.shape[1]:8;
  }
  static async create(file:string):Promise<BrowserPolicy> {
    const response=await fetch(`${import.meta.env.BASE_URL}models/${file}`);
    if(!response.ok) throw new Error("The policy could not be loaded. Try reloading the page.");
    const model=await response.arrayBuffer();
    if(await hasGraphics()) {
      const {ort}=await import("./ort-gpu");
      try{return new BrowserPolicy(await ort.InferenceSession.create(model,{executionProviders:["webgpu"]}),"WebGPU",ort);}
      catch { /* The CPU backend also works without a graphics processor. */ }
    }
    const {ort}=await import("./ort-cpu");
    return new BrowserPolicy(await ort.InferenceSession.create(model,{executionProviders:["wasm"]}),"WASM",ort);
  }

  async sample(observation:Float32Array,noise?:Float32Array, ticket?:InferenceTicket):Promise<number[][]> {
    const values:Record<string,ort.Tensor>={observation:new this.api.Tensor("float32",observation,[1,56])};
    if(this.engine.inputNames.includes("noise")) {
      noise??=Float32Array.from({length:this.horizon*3},()=>Math.sqrt(-2*Math.log(Math.max(Math.random(),1e-8)))*Math.cos(2*Math.PI*Math.random()));
      values.noise=new this.api.Tensor("float32",noise,[1,this.horizon,3]);
    }
    if (this.engine.inputNames.includes("previous")) {
      if (!ticket) throw new Error("Real-time policy requires committed actions.");
      values.previous = new this.api.Tensor("float32", Float32Array.from(ticket.previous.flat()), [1,this.horizon,3]);
      values.weights = new this.api.Tensor("float32", Float32Array.from(ticket.weights), [1,this.horizon,1]);
      values.frozen = new this.api.Tensor("bool", Uint8Array.from(ticket.frozen.map(Number)), [1,this.horizon,1]);
    }
    const output=await this.run(values);
    const data=output.actions;
    return Array.from({length:data.length/3},(_,i)=>Array.from(data.slice(i*3,i*3+3)));
  }
  async novelty(observation:Float32Array):Promise<number> {
    const output=await this.run({observation:new this.api.Tensor("float32",observation,[1,56])});
    return output.novelty[0];
  }
  private run(values:Record<string,ort.Tensor>):Promise<Record<string,Float32Array>> {
    const operation=this.queue.then(async()=>{
      let output:Record<string,ort.Tensor>|undefined;
      try {
        const start=performance.now();output=await this.engine.run(values);this.milliseconds=performance.now()-start;
        return Object.fromEntries(Object.entries(output).map(([key,value])=>[key,Float32Array.from(value.data as Float32Array)]));
      } finally {
        Object.values(values).forEach(tensor=>tensor.dispose());
        if(output)Object.values(output).forEach(tensor=>tensor.dispose());
      }
    });
    this.queue=operation.then(()=>undefined,()=>undefined);
    return operation;
  }
  async dispose(){await this.queue;await this.engine.release();}
}
