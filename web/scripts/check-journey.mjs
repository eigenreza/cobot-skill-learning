import puppeteer from "puppeteer-core";
import {readFile,writeFile} from "node:fs/promises";
import {createRequire} from "node:module";
const require=createRequire(import.meta.url),address=process.env.SITE_URL??"http://localhost:4173/cobot-skill-learning/";
const browser=await puppeteer.launch({executablePath:process.env.CHROME_PATH,headless:process.env.HEADED!=="1",args:["--enable-unsafe-swiftshader"]});
const report={checks:[],errors:[]};
try{
 const page=await browser.newPage();page.on("pageerror",error=>report.errors.push(String(error)));page.setDefaultTimeout(30000);
 const check=(label,value)=>{if(!value)throw Error(label);report.checks.push(label);};
 const open=async(query="")=>{const view=new URLSearchParams(query).get("view"),live=!view||view==="live";await page.goto(address+"?"+query,{waitUntil:live?"domcontentloaded":"networkidle0"});if(live)await page.waitForSelector("main h1");};
 const click=async(text,selector="button")=>{const nodes=await page.$$(selector);for(const node of nodes)if(await node.evaluate(n=>n.textContent.trim())===text){await node.click();return;}throw Error("Missing control: "+text);};
 const heading=title=>page.waitForFunction(value=>document.querySelector("h1")?.textContent===value,{},title);
 const ready=async()=>{await page.waitForSelector("canvas[data-policy]");await page.waitForFunction(()=>!document.querySelector(".workspace-loading"));};
 await page.setViewport({width:1366,height:768});await page.emulateMediaFeatures([{name:"prefers-reduced-motion",value:"reduce"}]);
 await open("task=insert&policy=flow&delay=200&execution=rtc&backend=wasm");await ready();
 await click("Learning","header nav button");await heading("Learning");await click("Speed","header nav button");await heading("Speed");
 await page.goBack();await heading("Learning");check("Back restores the previous page",new URL(page.url()).searchParams.get("view")==="learning");
 await page.goBack();await ready();check("Back restores live task, policy and controls",await page.evaluate(()=>document.querySelector("#task").value==="insert"&&document.querySelector("#policy").value==="flow"&&document.querySelector("#delay").value==="200"&&document.querySelector("#scheme").value==="rtc"));
 await page.goForward();await heading("Learning");await page.goForward();await heading("Speed");check("Forward restores the next page",(await page.title()).startsWith("Speed |"));
 await click("Push");await page.waitForFunction(()=>document.querySelector('.context-line')?.textContent.includes("Push the T"));check("Speed changes task in place",new URL(page.url()).searchParams.get("task")==="push");
 await click("Insert");await page.waitForFunction(()=>[...document.querySelectorAll("svg text")].some(n=>n.textContent==="2-step Flow"));check("Speed keeps the insertion highlight after task changes",true);
 await click("Robustness","header nav button");await heading("Robustness");await click("Baseline");await click("Live","header nav button");await ready();check("Returning from another page normalizes incompatible execution",await page.$eval("#scheme",n=>n.value)==="wait");
 await open("policy=act&execution=rtc&delay=38&play=0&backend=wasm");await ready();check("Shared controls agree with execution",await page.evaluate(()=>document.querySelector("#scheme").value==="wait"&&document.querySelector("#delay").value==="50"&&new URLSearchParams(location.search).get("execution")==="wait"));
 check("Unsupported monitor and doubt switches show off",await page.$$eval('input[type="checkbox"]:disabled',nodes=>nodes.length===2&&nodes.every(n=>!n.checked)));
 check("Frequent timing updates are outside the announcement region",await page.$eval('.status-bar',n=>!n.hasAttribute('aria-live')&&!n.hasAttribute('role')&&n.querySelector('[role="status"]').textContent==='Paused'));
 await page.focus('[aria-label="Play simulation"]');await page.keyboard.press("Enter");await page.waitForFunction(()=>Number(document.querySelector('canvas').dataset.steps)>8);check("Keyboard starts paused physics",true);
 await open("view=speed&speed=invalid");await page.waitForSelector(".result-chart");check("Invalid view falls back to selected solver view",await page.$eval('[aria-label="View"] [aria-pressed="true"]',n=>n.textContent)==="Solver steps");

 await open("view=learning&task=push");await page.waitForSelector(".finding");await click("Smoothness");
 const summary=await (await fetch(address+"data/summary.json")).json();
 const pushAct=summary.cells.find(c=>c.study==="main"&&c.task==="push"&&c.input==="state"&&c.family==="act"&&c.count===50);
 check("Smoothness headline follows the selected frozen metric",await page.$eval(".finding",(n,value)=>n.textContent.includes(value)&&n.textContent.includes("jerk")&&!n.textContent.includes("completes"),pushAct.metrics.jerk.mean.toFixed(2)));
 await click("Success");check("Success headline returns when the measure changes",(await page.$eval(".finding",n=>n.textContent)).includes("completes"));
 await click("Practice and help",".guide-nav a");await page.waitForFunction(()=>document.activeElement.id==="practice");check("Learning section link moves and focuses its target",await page.evaluate(()=>location.hash==="#practice"&&Math.abs(document.querySelector('#practice').getBoundingClientRect().top-20)<3&&document.activeElement.id==='practice'));
 await open("view=robustness#original-sweep");await page.waitForSelector(".heatmap");
 check("Deep link waits for loaded results before scrolling",await page.evaluate(()=>Math.abs(document.querySelector('#original-sweep').getBoundingClientRect().top-20)<3));
 check("Perturbation multipliers have explicit baseline and units",await page.$eval('#original-sweep',n=>n.textContent.includes('1× is unchanged')&&n.textContent.includes('Table friction multiplier')&&n.textContent.includes('Multiplier 0.25×')));
 await open("view=speed&speed=hardware&task=push&backend=wasm");await page.waitForSelector('table tbody tr');
 const hardwareTask=task=>page.$$eval('[aria-label="Scrollable hardware timing"] tbody tr', (rows,prefix)=>rows.length===12&&rows.every(n=>n.children[1].textContent.includes(prefix)),task+'-');
 check("Hardware initially shows only the selected Push models",await hardwareTask('push'));
 await click("Insert");check("Hardware task selector filters every timing row",await hardwareTask('insert'));
 const requested=[];page.on('request',request=>requested.push(request.url()));
 await click("Measure this browser");await page.waitForFunction(()=>document.body.textContent.includes('Your browser: median'),{timeout:180000});
 check("Device timing runs the selected Insert model",requested.some(url=>url.endsWith('/insert-flow.onnx'))&&!requested.some(url=>url.endsWith('/push-flow.onnx'))&&(await page.$eval('section [role="status"]',n=>n.textContent)).includes('Insert Flow'));
 await click("Push");check("Task change clears the previous device timing",await page.$eval('section [role="status"]',n=>n.textContent===''));
 await open("view=doubt&episode=insert-doubt-missed");await page.waitForSelector('.metrics-row');
 check("Small samples withhold intervals without discarding episode counts",await page.$$eval('.metric',nodes=>nodes.filter(n=>n.querySelector('strong').textContent==='Too few').length===2&&nodes.filter(n=>n.querySelector('strong').textContent==='Too few').every(n=>n.textContent.includes('Estimate withheld')&&!n.textContent.includes('95% interval'))));
 await open("play=0&backend=wasm");await ready();
 check("Episode resets are immediately visible without scrolling controls",await page.$eval('.reset-row',n=>{const box=n.getBoundingClientRect(),panel=n.parentElement.getBoundingClientRect();return box.top>=panel.top&&box.bottom<=panel.bottom;}));
 await page.click('#timing-options>summary');
 await page.select('#scheme','switch');check("Execution explanation follows its selector",await page.$eval('#execution-help',n=>n.textContent.includes('time-aligned')));
 await page.click('#safety-options>summary');
 await page.select('#safety','Path');check("Safety explanation follows its selector",await page.$eval('#safety-help',n=>n.textContent.includes('requested direction')));
 const axe=await readFile(require.resolve("axe-core/axe.min.js"),"utf8");
 for(const width of [320,375,700,768,1366]){
  await page.setViewport({width,height:900});
  for(const view of ["how","learning","speed"]){
   await open("view="+view+"&task=insert");await page.waitForSelector(view==="how"?'.key-results tbody tr':'.result-chart');
   await page.addScriptTag({content:axe});const layout=await page.evaluate(async()=>({overflow:document.documentElement.scrollWidth>innerWidth+1,violations:(await window.axe.run(document,{runOnly:{type:"tag",values:["wcag2a","wcag2aa","wcag21aa"]}})).violations.filter(v=>["serious","critical"].includes(v.impact)).map(v=>v.id),chart:[...document.querySelectorAll('.result-chart')].map(n=>({font:parseFloat(getComputedStyle(n.querySelector('text')).fontSize)*n.getBoundingClientRect().width/n.viewBox.baseVal.width}))}));
   check(`${view} at ${width}: readable chart text, no page overflow or accessibility violations`,!layout.overflow&&!layout.violations.length&&layout.chart.every(c=>c.font>=12.9));
   if(width===375||width===1366)await page.screenshot({path:`../runs/journey-${view}-${width}.png`,fullPage:true});
  }
 }
 await page.setViewport({width:375,height:812});await open('task=shared');check("Phone identifies the shared-space fallback",(await page.$eval('.mobile-video',n=>n.textContent)).includes('without a person'));
 await page.select('.mobile-video select','insert');await page.waitForFunction(()=>document.querySelector('video').src.includes('insert-flow'));check("Phone changes recorded task",new URL(page.url()).searchParams.get('task')==='insert');
 await page.screenshot({path:'../runs/journey-phone.png',fullPage:true});
 await page.setViewport({width:1366,height:768});let blocked='push-act.onnx';await page.setRequestInterception(true);page.on('request',request=>request.url().endsWith(blocked)&&blocked?request.respond({status:503,contentType:'text/plain',body:'Temporarily unavailable'}):request.continue());
 await open('backend=wasm');await page.waitForSelector('.workspace-loading button');check("Failed loading stops the spinner and offers recovery",await page.$('.loading-symbol')===null);blocked='';await click('Retry workspace');await ready();await page.waitForFunction(()=>!document.querySelector('.workspace-loading'));check("Retry recovers a failed policy load",true);
 blocked='available.json';await open('backend=wasm');await page.waitForFunction(()=>document.body.textContent.includes('Retry policy list'));blocked='';await click('Retry policy list');await page.waitForFunction(()=>!document.querySelector('#policy option[value="flow"]').disabled);check("Policy-list failure is recoverable",true);
 blocked='data/summary.json';await open('view=learning');await page.waitForFunction(()=>document.querySelector('.empty-state')?.textContent.includes('Try again'));blocked='';await click('Try again');await page.waitForSelector('.result-chart');check("Results failure is recoverable",true);
 blocked='data/replays.json';await open('view=doubt');await page.waitForFunction(()=>document.body.textContent.includes('Recorded episodes could not load'));blocked='';await click('Try again');await page.waitForSelector('.replay video');check("Replay failure is described accurately and recoverable",true);
 check("No browser script errors",!report.errors.length);
}catch(error){report.failure=String(error);process.exitCode=1;}finally{await writeFile('../runs/journey-check.json',JSON.stringify(report,null,2)+'\n');await browser.close();console.log(JSON.stringify(report));}
