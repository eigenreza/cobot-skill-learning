import {createRoot} from "react-dom/client";
import {useEffect,useState} from "react";
import "@fontsource/inter/latin-400.css";
import "./style.css";
import {Footer} from "./components/Footer";
import {measureDevice,timingIntervals,type Timing} from "./browser-timing";
declare global {interface Window {measurementResult?:Timing;measurementError?:string;parityResult?:unknown;parityError?:string}}
function Measurement(){
 const [status,setStatus]=useState("Loading the timing inputs"),[result,setResult]=useState<ReturnType<typeof timingIntervals>>();
 useEffect(()=>{let disposed=false;const query=new URLSearchParams(location.search);
  if(query.get("verify")==="1"){
   void import("./browser-check").then(module=>module.checkPolicies(setStatus)).then(value=>{window.parityResult=value;setStatus("Cross-runtime policy checks passed.");}).catch(error=>{window.parityError=String(error);setStatus(error.message);});
  }else void measureDevice(query.get("model")??"push-flow.onnx",setStatus,()=>disposed).then(value=>{if(value){window.measurementResult=value;setResult(timingIntervals(value.milliseconds));}}).catch(error=>{window.measurementError=String(error);setStatus(error.message);});
  return()=>{disposed=true;};
 },[]);
 const format=(value:{value:number;low:number;high:number})=>`${value.value.toFixed(2)} ms [${value.low.toFixed(2)}, ${value.high.toFixed(2)}]`;
 return <><header><a className="wordmark" href="./">cobot skill learning</a><a className="github" href="https://github.com/eigenreza/cobot-skill-learning">GitHub</a></header><main><article><p className="eyebrow">POLICY TIMING</p><h1>Inference on this device.</h1><p>This check measures repeated policy calls after warming the runtime. Keep the page visible while it runs.</p><p role="status">{status}</p>{result&&<><p className="finding">Your browser: {format(result.p50)} per call at the median.</p><p>p99: {format(result.p99)}. Largest observed call: {result.maximum.toFixed(2)} ms.</p><p>Intervals use a circular block bootstrap with blocks of 25 calls and 2,000 resamples. The model executes 100 warm-up calls before the 1,000 timed calls.</p></>}<a href="./?view=speed">Return to the speed comparison</a></article></main><Footer/></>;
}
createRoot(document.getElementById("root")!).render(<Measurement/>);
