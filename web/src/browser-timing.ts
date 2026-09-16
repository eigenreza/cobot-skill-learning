import {BrowserPolicy} from "./policy";
export type Timing={backend:string;model:string;calls:number;warmup:number;milliseconds:number[];firstOutput:number[]};
export type Quantile={value:number;low:number;high:number};
export function timingIntervals(values:number[]):{p50:Quantile;p99:Quantile;maximum:number}{
 if(values.length<1000)throw Error("At least 1,000 timing calls are required.");
 const quantile=(sorted:number[],p:number)=>{const at=(sorted.length-1)*p,index=Math.floor(at);return sorted[index]+(sorted[Math.min(index+1,sorted.length-1)]-sorted[index])*(at-index);};
 let state=7301;const random=()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state/4294967296;};
 const p50:number[]=[],p99:number[]=[];
 for(let repeat=0;repeat<2000;repeat++){
  const sample:number[]=[];
  while(sample.length<values.length){const start=Math.floor(random()*values.length);for(let k=0;k<25&&sample.length<values.length;k++)sample.push(values[(start+k)%values.length]);}
  sample.sort((a,b)=>a-b);p50.push(quantile(sample,.5));p99.push(quantile(sample,.99));
 }
 const sorted=[...values].sort((a,b)=>a-b);p50.sort((a,b)=>a-b);p99.sort((a,b)=>a-b);
 return {p50:{value:quantile(sorted,.5),low:quantile(p50,.025),high:quantile(p50,.975)},p99:{value:quantile(sorted,.99),low:quantile(p99,.025),high:quantile(p99,.975)},maximum:sorted[sorted.length-1]};
}
export async function measureDevice(file:string,progress:(message:string)=>void,disposed:()=>boolean=()=>false):Promise<Timing|undefined>{
 if(!/^(push|insert)-(flow|student)(-int8)?\.onnx$/.test(file))throw Error("Unknown timing model.");
 const stem=file.replace("-int8","").replace(".onnx","");
 const response=await fetch(`${import.meta.env.BASE_URL}models/${stem}-timing-inputs.json`);
 if(!response.ok)throw Error("The timing inputs could not load.");
 const inputs=await response.json() as {observation:number[][];noise:number[][][]};
 const policy=await BrowserPolicy.create(file);
 try{
  if(new URLSearchParams(location.search).get("backend")==="webgpu"&&policy.backend!=="WebGPU")throw Error("WebGPU is unavailable in this browser.");
  const observations=inputs.observation.map(x=>Float32Array.from(x)),noise=inputs.noise.map(x=>Float32Array.from(x.flat()));
  const calls=1000,warmup=100,milliseconds:number[]=[];let firstOutput:number[]=[];
  progress("Warming the policy");
  for(let i=0;i<warmup;i++){if(disposed())return;await policy.sample(observations[i%observations.length],noise[i%noise.length]);}
  for(let i=0;i<calls;i++){
   if(disposed())return;
   const began=performance.now(),output=await policy.sample(observations[i%observations.length],noise[i%noise.length]);
   milliseconds.push(performance.now()-began);if(i===0)firstOutput=output.flat();
   if(i%100===0){progress(`Measured ${i} of ${calls} calls`);await new Promise(resolve=>setTimeout(resolve,0));}
  }
  progress(`Finished ${calls} calls with ${policy.backend}`);
  return {backend:policy.backend,model:file,calls,warmup,milliseconds,firstOutput};
 }finally{await policy.dispose();}
}
