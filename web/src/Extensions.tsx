import {useEffect,useRef,useState} from "react";
import type {Estimate} from "./Results";

type Measures=Record<string,Estimate>;
type NoiseRow={budget:number;selected_checkpoint:number;metrics:Measures;paired_minus_base:Measures};
export type Extensions={
 path_safety?:{selection:{horizon:number;stop:number};modes:Record<string,Measures>;paired_path_minus_barrier:Measures;default:string};
 noise_practice?:{curve:NoiseRow[];validation:{budget:number;success:number}[];promote:boolean;cost:{total_episodes:number;episodes_per_seed:number;simulated_seconds:number;recovery_overhead?:{recomputed_completed_episodes:number;discarded_partial_episodes_upper_bound:number}|null}};
};
const labels:Record<string,string>={none:"None",classic:"Classic",barrier:"Barrier",path:"Along path"};
function value(v:Estimate|undefined,kind="%"){
 if(!v||v.mean===null||v.status!=="measured")return v?.status==="too few"?"Too few":"Pending";
 const f=(x:number)=>kind==="%"?`${(x*100).toFixed(1)}%`:kind==="pp"?`${(x*100).toFixed(1)} pp`:`${x.toFixed(kind===" m"?3:2)}${kind}`;
 return `${f(v.mean)} [${f(v.low!)}, ${f(v.high!)}]`;
}
function Table({label,headers,rows}:{label:string;headers:string[];rows:React.ReactNode[][]}){
 const scroll=useRef<HTMLDivElement>(null),[overflow,setOverflow]=useState(false);
 useEffect(()=>{const node=scroll.current;if(!node)return;const measure=()=>setOverflow(node.scrollWidth>node.clientWidth+1);const observer=new ResizeObserver(measure);observer.observe(node);if(node.firstElementChild)observer.observe(node.firstElementChild);measure();return()=>observer.disconnect();},[rows.length,headers.length]);
 return <><div ref={scroll} className="table-scroll" tabIndex={0} role="region" aria-label={label}><table><thead><tr>{headers.map(h=><th key={h}>{h}</th>)}</tr></thead><tbody>{rows.map((row,i)=><tr key={i}>{row.map((cell,j)=>j===0?<th key={j}>{cell}</th>:<td key={j}>{cell}</td>)}</tr>)}</tbody></table></div>{overflow&&<p className="scroll-hint">Scroll sideways for all columns.</p>}</>;
}
function SampleNote(){return <p>Frozen comparisons use three training seeds and 100 matching episodes per seed. Brackets show hierarchical 95% confidence intervals. Paired changes use the same episodes on both sides; pp means percentage points.</p>;}
export function PathSafetyResults({data}:{data:NonNullable<Extensions["path_safety"]>}){
 const modes=["none","classic","barrier","path"];
 return <section><h2>Braking along the learned path</h2><p>Along path scales the requested motion and replans after a sustained stop. Emergency separation behavior is allowed below the hard minimum distance. The original time limit and separation measure stay beside the two secondary outcomes.</p>
 <Table label="Safety primary and secondary outcomes" headers={["Filter","Completion by 15 s","Any violation by 15 s","Violation while moving by 15 s","Completion by 25 s"]} rows={modes.map(mode=>[labels[mode],...['success','violation','moving_violation','success_25_seconds'].map(key=>value(data.modes[mode][key]))])}/>
 <SampleNote/><p>Moving violations require measured tool speed above 1 cm/s. The 25 s endpoint continues the same episode without resetting. The default shared-workspace filter is {labels[data.default]}.</p>
 <details className="details"><summary>Details</summary><p>Validation selected a prediction horizon of {data.selection.horizon} s and replanning after {data.selection.stop} s stopped. Along path changes completion by {value(data.paired_path_minus_barrier.success,"pp")} and any separation violation by {value(data.paired_path_minus_barrier.violation,"pp")} relative to Barrier.</p>
 <Table label="Safety diagnostic outcomes" headers={["Filter","Mean minimum distance","Time among 15 s successes","Infeasible steps","Prediction-error steps","Emergency steps","Replans"]} rows={modes.map(mode=>[labels[mode],value(data.modes[mode].minimum_distance," m"),value(data.modes[mode].success_seconds," s"),...['infeasible_steps','prediction_error_steps','emergency_retreat_steps','replans'].map(key=>value(data.modes[mode][key],""))])}/>
 <p>The direction-preserving guarantee applies only when the linear constraints are feasible and the stated motion bounds hold. It does not prevent a person from approaching an already stopped arm.</p></details></section>;
}
export function NoisePracticeDetails({data}:{data:NonNullable<Extensions["noise_practice"]>}){return <section><h3>Practice by choosing the policy's input noise</h3><p>The generative policy stays frozen. A small actor learns which starting noise leads to successful pushes. The budget counts episodes in the retained training sequence; validation may select an earlier checkpoint.</p>{data.curve.every(row=>row.selected_checkpoint===0)&&<p>Validation retained the original Flow sampler at every budget. The curve therefore reuses its frozen evaluation.</p>}<Table label="Noise-space practice selections" headers={["Practice budget per seed","Selected checkpoint, episodes","Completion","Paired change from base"]} rows={data.curve.map(row=>[row.budget,row.selected_checkpoint,value(row.metrics.success),value(row.paired_minus_base.success,"pp")])}/><SampleNote/><h4>Validation selection scores</h4><Table label="Noise-space validation scores" headers={["Checkpoint, episodes","Validation completion"]} rows={data.validation.map(row=>[row.budget,`${(100*row.success).toFixed(1)}%`])}/><p>These fixed-set scores select checkpoints. They do not estimate performance on the frozen evaluation set.</p><p>The retained training sequences contain {data.cost.total_episodes.toLocaleString()} practice episodes across all training seeds. Insertion has no useful headroom for this study and is not run.</p>{data.cost.recovery_overhead&&<p>Recovery recomputed {data.cost.recovery_overhead.recomputed_completed_episodes} completed episodes and at most {data.cost.recovery_overhead.discarded_partial_episodes_upper_bound} partial episodes outside those budgets. The retained model updates and evaluation procedure are unchanged.</p>}</section>;}
