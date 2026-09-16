import {Physics,type ResetState} from "./physics";
import {history} from "./observation";
import {BrowserPolicy} from "./policy";
import type {InferenceTicket} from "./execution";
type Sample={noise:number[][];actions:number[][];ticket?:InferenceTicket};
type Case={task:"push"|"insert";start:ResetState;sequence:{action?:number[];observation:number[]}[];models:{file:string;sha256:string;samples:Sample[]}[]};
export async function checkPolicies(progress:(message:string)=>void){
 const response=await fetch(`${import.meta.env.BASE_URL}data/policy-parity.json`);
 if(!response.ok)throw Error("Policy check inputs could not load.");
 const source=await response.text();
 const fixtureSha256=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",new TextEncoder().encode(source))),v=>v.toString(16).padStart(2,"0")).join("");
 const fixture=JSON.parse(source) as {observation_tolerance:number;action_tolerance:number;cases:Case[]};
 const reports=[];
 for(const item of fixture.cases){
  const physics=await Physics.create(item.task,progress);
  try{
   physics.resets=[item.start];
   for(const model of item.models){
    progress(`Checking ${model.file}`);
    const bytes=await fetch(`${import.meta.env.BASE_URL}models/${model.file}`).then(r=>r.arrayBuffer());
    const digest=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",bytes)),v=>v.toString(16).padStart(2,"0")).join("");
    if(digest!==model.sha256)throw Error("The checked model differs from its reference.");
    const policy=await BrowserPolicy.create(model.file);physics.reset();let previous=physics.observation();
    let observationError=0,actionError=0;
    try{
     for(let i=0;i<item.sequence.length;i++){
      const row=item.sequence[i];if(row.action)physics.step(row.action);
      const current=physics.observation();
      observationError=Math.max(observationError,...current.map((v,j)=>Math.abs(v-row.observation[j])));
      const sample=model.samples[i];
      const actions=await policy.sample(history(previous,current),Float32Array.from(sample.noise.flat()),sample.ticket);
      if(actions.length!==sample.actions.length||actions.some(row=>row.length!==3)||!actions.flat().every(Number.isFinite))throw Error(`Invalid policy output shape or values for ${model.file}.`);
      actionError=Math.max(actionError,...actions.flat().map((v,j)=>Math.abs(v-sample.actions.flat()[j])));
      previous=current;
     }
    }finally{await policy.dispose();}
    if(!Number.isFinite(observationError)||!Number.isFinite(actionError)||observationError>fixture.observation_tolerance||actionError>fixture.action_tolerance)throw Error(`Cross-runtime numerical check failed for ${model.file}.`);
    reports.push({model:model.file,model_sha256:digest,backend:policy.backend,states:item.sequence.length,observationError,actionError});
   }
  }finally{physics.dispose();}
 }
 return {fixture_sha256:fixtureSha256,observations:fixture.observation_tolerance,actions:fixture.action_tolerance,reports};
}
