import {useEffect,useState} from "react";
import {currentRoute,normalizeQuery,replaceQuery} from "./query";
import {Live} from "./Live";
import {Results} from "./Results";
import {About} from "./About";
import {Footer} from "./components/Footer";
const tabs=["Live","Learning","Speed","Doubt","Safety","Robustness","About"];
const tabView=(tab:string)=>tab==="About"?"how":tab.toLowerCase();
export function App(){
  const initial=currentRoute();
  const [view,setView]=useState(initial.view),[task,taskState]=useState(initial.task),[policy,policyState]=useState(initial.policy),[revision,setRevision]=useState(0);
  useEffect(()=>{const restore=()=>{replaceQuery(normalizeQuery(location.search));const next=currentRoute();setView(next.view);taskState(next.task);policyState(next.policy);setRevision(value=>value+1);};window.addEventListener("popstate",restore);return()=>window.removeEventListener("popstate",restore);},[]);
  useEffect(()=>{const title=view==="how"?"About":view[0].toUpperCase()+view.slice(1);document.title=`${title} | Cobot skill learning`;},[view]);
  function update(key:string,value:string){const next=new URLSearchParams(location.search);next.set(key,value);if(key==="task"||key==="policy")next.delete("experiment");replaceQuery(normalizeQuery(next.toString()));}
  const setTask=(value:string)=>{taskState(value);update("task",value);};
  const setPolicy=(value:string)=>{policyState(value);update("policy",value);};
  function select(value:string){if(value===view)return;const next=normalizeQuery(location.search);next.set("view",value);history.pushState(null,"",`?${next}`);setView(value);window.scrollTo(0,0);requestAnimationFrame(()=>document.getElementById("main")?.focus({preventScroll:true}));}
  return <><a className="skip-link" href="#main">Skip to content</a><header><a className="wordmark" href="?view=live"><svg width="25" height="28" viewBox="0 0 25 28" aria-hidden="true"><path d="M3 25h19M8 24v-6l9-8-7-6M8 18l-3-7 5-7M17 10l5 4" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round"/><circle cx="8" cy="18" r="3" fill="white" stroke="currentColor" strokeWidth="2"/><circle cx="17" cy="10" r="2" fill="white" stroke="currentColor" strokeWidth="2"/></svg><span>cobot<span className="wordmark-light">skill learning</span></span></a>
    <nav aria-label="Main navigation">{tabs.map(tab=><button key={tab} onClick={()=>select(tabView(tab))} aria-current={view===tabView(tab)?"page":undefined}>{tab}</button>)}</nav><a className="github" href="https://github.com/eigenreza/cobot-skill-learning">GitHub</a></header>
    <main id="main" tabIndex={-1} key={revision}>{view==="live"?<Live task={task} setTask={setTask} policy={policy} setPolicy={setPolicy}/>:view==="how"||view==="reproduce"?<About view={view}/>:<Results view={view} task={task} setTask={setTask} policy={policy} setPolicy={setPolicy}/>}</main><Footer/></>;
}
