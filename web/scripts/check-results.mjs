import puppeteer from "puppeteer-core";
import {readFile,writeFile} from "node:fs/promises";
import {createRequire} from "node:module";
const require=createRequire(import.meta.url),address=process.env.SITE_URL??"http://localhost:4173/cobot-skill-learning/";
const browser=await puppeteer.launch({executablePath:process.env.CHROME_PATH,headless:true,args:["--enable-unsafe-swiftshader"]});
const report={checks:[],errors:[]};
try{
 const page=await browser.newPage();page.on("pageerror",error=>report.errors.push(String(error)));
 await page.emulateMediaFeatures([{name:"prefers-reduced-motion",value:"reduce"}]);
 const axe=await readFile(require.resolve("axe-core/axe.min.js"),"utf8");
 async function open(query){await page.goto(address+"?"+new URLSearchParams(query),{waitUntil:"networkidle0"});await page.waitForFunction(()=>document.querySelector("article")&&!document.querySelector(".empty-state"));}
 async function choose(group,text){const element=await page.$(`[role="group"][aria-label="${group}"]`);if(!element)throw Error("Missing control group "+group);for(const button of await element.$$("button")){if((await button.evaluate(node=>node.textContent))===text){await button.click();return;}}throw Error("Missing control "+text);}
 async function inspect(label,width){
  for(const detail of await page.$$("details")){await detail.evaluate(node=>{node.open=true;});}
  await page.addScriptTag({content:axe});
  const state=await page.evaluate(async()=>({overflow:document.documentElement.scrollWidth>innerWidth+1,invalidNumbers:/\b(?:NaN|undefined|Infinity)\b/.test(document.body.innerText),violations:(await window.axe.run(document,{runOnly:{type:"tag",values:["wcag2a","wcag2aa","wcag21aa"]}})).violations.filter(row=>["serious","critical"].includes(row.impact)).map(row=>row.id)}));
  report.checks.push({label,width,...state});if(state.overflow||state.invalidNumbers||state.violations.length)throw Error("Result view failed: "+label);
 }
 async function exerciseReplay(label,width){
  await page.waitForFunction(()=>{const video=document.querySelector("video");return video&&video.readyState>=1&&video.duration>0&&document.querySelector('svg.result-chart line[stroke="#20323e"]');});
  const before=await page.$eval('svg.result-chart line[stroke="#20323e"]',node=>Number(node.getAttribute("x1")));
  await page.$eval("video",async node=>{await node.play();});
  await page.waitForFunction(()=>document.querySelector("video").currentTime>.25,{timeout:10000});
  const playback=await page.$eval("video",async node=>{node.pause();const ready=new Promise(resolve=>node.addEventListener("seeked",resolve,{once:true}));node.currentTime=node.duration*.6;await ready;return {seconds:node.currentTime,duration:node.duration,decodedWidth:node.videoWidth};});
  if(!playback.decodedWidth)throw Error("The recorded video did not decode.");
  await page.waitForFunction(before=>Number(document.querySelector('svg.result-chart line[stroke="#20323e"]')?.getAttribute("x1"))>before+2,{},before);
  report.checks.push({label:"playback "+label,width,...playback});
  if(width===1440&&["push-doubt-caught","insert-doubt-missed","safety Barrier"].includes(label))await (await page.$("video")).screenshot({path:"../runs/replay-"+label.toLowerCase().replaceAll(" ","-")+".png"});
 }
 for(const width of [1440,768,375]){
  await page.setViewport({width,height:1000,deviceScaleFactor:1});
  await open({view:"how"});
  await page.waitForFunction(()=>document.querySelector('[aria-labelledby="key-results"] tbody tr'));
  const headlines=await page.$$eval('[aria-labelledby="key-results"] tbody tr',nodes=>nodes.map(node=>({capability:node.querySelector('th').textContent,result:node.querySelector('td').textContent})));
  const expected=JSON.parse(await readFile('public/data/summary.json','utf8')).key_results.map(({capability,result})=>({capability,result}));
  if(expected.length<7||JSON.stringify(headlines)!==JSON.stringify(expected))throw Error("Site headline differs from generated fixed endpoints.");
  await inspect("shared key results",width);
  await open({view:"learning",task:"push"});
  for(const task of ["Push","Insert"]){await choose("Task",task);for(const measure of ["Success","Smoothness"]){await choose("Measure",measure);await inspect("learning "+task+" "+measure,width);}}
  for(const task of ["push","insert"]){await open({view:"speed",task});for(const view of ["Solver steps","Delay","Hardware"]){await choose("View",view);await inspect("speed "+task+" "+view,width);if(view==="Solver steps"&&task==="insert"){const marked=await page.$$eval('svg.result-chart text',nodes=>nodes.some(node=>node.textContent==='2-step Flow'));if(!marked)throw Error('Two-step Flow point is not marked.');}if(width===1440&&task==="push")await page.screenshot({path:"../runs/results-speed-"+view.toLowerCase().replaceAll(" ","-")+".png",fullPage:true});}}
  await open({view:"doubt"});const episodes=await page.$$eval("select option",nodes=>nodes.map(node=>node.value));
  for(const value of episodes){await page.select("select",value);await page.waitForFunction(value=>new URLSearchParams(location.search).get("episode")===value,{},value);await exerciseReplay(value,width);await inspect("doubt "+value,width);}
  await open({view:"safety"});for(const filter of await page.$$eval('[aria-label="Filter"] button',nodes=>nodes.map(node=>node.textContent))){await choose("Filter",filter);await exerciseReplay("safety "+filter,width);await inspect("safety "+filter,width);}
  await open({view:"reproduce"});await page.waitForFunction(()=>document.querySelectorAll("tbody tr").length>0);await inspect("reproduce training records",width);
  await open({view:"robustness",policy:"act"});const policies=await page.$$eval('[aria-label="Policy"] button',nodes=>nodes.map(node=>node.textContent));if(policies.join(",")!=="Baseline,Flow")throw Error("Perturbation controls include an unmeasured policy.");for(const policy of policies){await choose("Policy",policy);await inspect("robustness "+policy,width);}
 }
 await page.setViewport({width:1440,height:1000,deviceScaleFactor:1});await open({view:"speed",speed:"hardware"});
 for(const button of await page.$$("button")){if((await button.evaluate(node=>node.textContent))==="Measure this browser"){await button.click();break;}}
 await page.waitForFunction(()=>document.querySelector('[role="status"]')?.textContent.includes("1000 calls"),{timeout:90000});
 report.checks.push({label:"live browser measurement",width:1440,completed:true});
 if(report.errors.length)throw Error("Result-page script errors occurred.");
}catch(error){report.failure=String(error);process.exitCode=1;}
finally{await browser.close();await writeFile("../runs/results-check.json",JSON.stringify(report,null,2)+"\n");console.log(JSON.stringify(report,null,2));}
