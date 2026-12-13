import puppeteer from "puppeteer-core";
import {readFile,writeFile} from "node:fs/promises";
import {createRequire} from "node:module";
const require=createRequire(import.meta.url),address=process.env.SITE_URL??"http://localhost:4173/cobot-skill-learning/";
const browser=await puppeteer.launch({executablePath:process.env.CHROME_PATH,headless:true,args:["--enable-unsafe-swiftshader"]});
const report={checks:[],errors:[]};
try{
 const page=await browser.newPage();page.setDefaultTimeout(30000);page.on("pageerror",error=>report.errors.push(String(error)));
 const check=(label,value)=>{if(!value)throw Error(label);report.checks.push(label);};
 const open=async(query)=>{await page.goto(address+"?"+query,{waitUntil:"domcontentloaded"});await page.waitForSelector("main h1");};
 const ready=async()=>{await page.waitForSelector("canvas[data-policy]");await page.waitForFunction(()=>!document.querySelector(".workspace-loading"));};
 await page.setViewport({width:1366,height:768});
 await open("view=how#controls");
 await page.waitForFunction(()=>Math.abs(document.getElementById('controls').getBoundingClientRect().top)<=25);
 check("A direct guide link scrolls to its section after rendering",true);
 await open("view=how");await page.waitForSelector(".key-results tbody tr");
 check("About is a selected top-level page",await page.$eval('header nav [aria-current="page"]',n=>n.textContent)==="About"&&(await page.title()).startsWith("About |"));
 check("Guide section links resolve to visible headings",await page.$$eval('.guide-nav a',nodes=>nodes.length===6&&nodes.every(n=>document.getElementById(n.hash.slice(1))?.getBoundingClientRect().height>0)));
 check("Guide distinguishes frozen results, live controls and training",await page.$eval("main",n=>["No interaction trains or updates a model","charts do not update","It is not the noise-space actor","does not prove equivalence"].every(text=>n.textContent.includes(text))));
 const links=await page.$$eval('.start-experiment',nodes=>nodes.map(n=>n.getAttribute('href')));
 check("Four guided starting points are available",links.length===4);
 const expected=[{task:"push",policy:"act",safety:"Off",scheme:"wait",delay:"0",monitor:false},{task:"insert",policy:"flow-long",safety:"Off",scheme:"rtc",delay:"200",monitor:false},{task:"shared",policy:"flow",safety:"Barrier",scheme:"wait",delay:"0",monitor:false},{task:"push",policy:"flow",safety:"Off",scheme:"wait",delay:"0",monitor:true}];
 for(let i=0;i<links.length;i++){
  await open(links[i].slice(1)+"&backend=wasm");await ready();
  const actual=await page.evaluate(()=>({task:document.querySelector('#task').value,policy:document.querySelector('#policy').value,safety:document.querySelector('#safety').value,scheme:document.querySelector('#scheme').value,delay:document.querySelector('#delay').value,monitor:document.querySelector('.control-panel input[type="checkbox"]').checked,paused:!!document.querySelector('[aria-label="Play simulation"]'),steps:Number(document.querySelector('canvas').dataset.steps)}));
  check(`Starting point ${i+1} loads its advertised configuration, paused`,Object.entries(expected[i]).every(([key,value])=>actual[key]===value)&&actual.paused&&actual.steps===0);
  check(`Starting point ${i+1} keeps instructions beside the selected example`,await page.evaluate(()=>!!document.querySelector('.workspace-starts a[aria-current]')&&!!document.querySelector('.experiment-prompt')&&document.querySelector('.page-intro').textContent.includes('Press Play')));
  check(`Starting point ${i+1} keeps Play visible without scrolling`,await page.$eval('[aria-label="Play simulation"]',n=>{const r=n.getBoundingClientRect();return r.top>=0&&r.bottom<=innerHeight&&r.left>=0&&r.right<=innerWidth;}));
  if(i>0)check(`Starting point ${i+1} opens its relevant settings`,await page.$eval(['#timing-options','#safety-options','#monitor-options'][i-1],n=>n.open));
  await page.click('[aria-label="Play simulation"]');await page.waitForFunction(()=>Number(document.querySelector('canvas').dataset.steps)>12);
  check(`Starting point ${i+1} runs the actual learned policy`,true);
  await page.click('[aria-label="Pause simulation"]');
  check(`Starting point ${i+1} can pause and keeps timing out of announcements`,await page.$('.status-bar[aria-live]')===null);
 }
 await open("view=live&task=push&policy=act&play=0&bubble=1&safety=Off&backend=wasm");await ready();
 check("The bubble does not imply an active safety filter",(await page.$eval('.distance-readout',n=>n.textContent)).includes("Safety filter off"));
 check("Default settings are grouped without hiding task and policy",await page.evaluate(()=>[...document.querySelectorAll('.control-group')].every(n=>!n.open)&&document.querySelector('#task').getBoundingClientRect().height>0&&document.querySelector('#policy').getBoundingClientRect().height>0));
 await page.focus('#timing-options>summary');await page.keyboard.press('Enter');await page.focus('#delay');await page.keyboard.press('End');
 check("Keyboard opens Timing and changes the delay",await page.$eval('#delay',n=>n.value)==='300');
 await page.click('#timing-options>summary');await page.click('#safety-options>summary');
 check("Closed settings retain their values through another control update",await page.$eval('#timing-options',n=>!n.open&&n.querySelector('summary').textContent.includes('300 ms')));
 await page.click('.workspace-starts a[href*="experiment=delay"]');await ready();
 await page.focus('.experiment-prompt summary');await page.keyboard.press('Enter');
 check("What to watch opens by keyboard and links to measured results",await page.$eval('.experiment-prompt details',n=>n.open&&n.querySelector('a').href.includes('view=speed')));
 await page.focus('#delay');await page.keyboard.press('End');await page.reload({waitUntil:'domcontentloaded'});await ready();
 check("Shared addresses retain the experiment guidance and changed setting",await page.evaluate(()=>new URLSearchParams(location.search).get('experiment')==='delay'&&document.querySelector('#delay').value==='300'&&!!document.querySelector('.experiment-prompt')));
 await page.click('.experiment-prompt summary');await page.click('.restart-example');await ready();
 check("Reset this experiment restores its controls and paused start",await page.evaluate(()=>document.querySelector('#delay').value==='200'&&document.querySelector('#scheme').value==='rtc'&&!!document.querySelector('[aria-label="Play simulation"]')&&Number(document.querySelector('canvas').dataset.steps)===0));
 await page.select('#policy','act');await ready();
 check("A manual policy change clears guidance for the previous example",await page.evaluate(()=>!new URLSearchParams(location.search).has('experiment')&&!document.querySelector('.experiment-prompt')&&!document.querySelector('.workspace-starts a[aria-current]')));
 await page.select('#task','push');await ready();
 await page.select('#task','insert');await page.waitForFunction(()=>document.querySelector('canvas')?.dataset.task==='insert'&&!document.querySelector('.workspace-loading'));
 check("Insertion instructions name the movable fixture",(await page.$eval('.page-intro',n=>n.textContent)).includes("Drag the hole fixture"));
 const axe=await readFile(require.resolve("axe-core/axe.min.js"),"utf8");
 for(const width of [768,1024,1366]){
  await page.setViewport({width,height:768});await open('view=live&play=0&backend=wasm');await ready();
  await page.$$eval('.control-group,.overlay-options',nodes=>nodes.forEach(n=>{n.open=true;}));await page.addScriptTag({content:axe});
  const result=await page.evaluate(async()=>({overflow:document.documentElement.scrollWidth>innerWidth+1,violations:(await window.axe.run(document,{runOnly:{type:'tag',values:['wcag2a','wcag2aa','wcag21aa']}})).violations.map(v=>v.id),links:[...document.querySelectorAll('.workspace-starts nav a')].map(n=>{const r=n.getBoundingClientRect();return {left:r.left,right:r.right,height:r.height};})}));
  check(`Expanded live controls at ${width}: no overflow or accessibility violations`,!result.overflow&&!result.violations.length&&result.links.length===4&&result.links.every(r=>r.left>=0&&r.right<=width&&r.height>=34));
  await page.$eval('.control-panel',node=>{node.scrollTop=node.scrollHeight;});
  const toolbar=await page.evaluate(()=>{const panel=document.querySelector('.control-panel'),bounds=panel.getBoundingClientRect();return panel.scrollTop>0&&[...document.querySelectorAll('.control-actions button')].length===3&&[...document.querySelectorAll('.control-actions button')].every(node=>{const r=node.getBoundingClientRect(),hit=document.elementFromPoint(r.left+r.width/2,r.top+r.height/2);return r.top>=bounds.top&&r.bottom<=Math.min(bounds.bottom,innerHeight)&&node.contains(hit);});});
  check(`Scrolled settings at ${width}: playback and reset remain visible and clickable`,toolbar);
  await page.click('[aria-label="Play simulation"]');await page.waitForFunction(()=>Number(document.querySelector('canvas').dataset.steps)>0);await page.click('[aria-label="Pause simulation"]');
  await page.click('.control-actions .reset-row button');await page.waitForFunction(()=>Number(document.querySelector('canvas').dataset.steps)===0);
  await page.focus('#delay');await page.keyboard.press('End');
  check(`Keyboard reaches settings below the fixed controls at ${width}`,await page.$eval('#delay',node=>{const r=node.getBoundingClientRect(),bar=document.querySelector('.control-actions').getBoundingClientRect();return node.value==='300'&&r.top>=bar.bottom&&node.contains(document.elementFromPoint(r.left+r.width/2,r.top+r.height/2));}));
  await page.screenshot({path:`../runs/workspace-${width}.png`,fullPage:true});
 }
 for(const width of [320,375,700,768,1024,1366,1920]){
  await page.setViewport({width,height:900});await open("view=how");await page.waitForSelector('.key-results tbody tr');
  await page.$$eval('.guide-disclosure',nodes=>nodes.forEach(n=>n.open=true));await page.addScriptTag({content:axe});
  const result=await page.evaluate(async()=>({overflow:document.documentElement.scrollWidth>innerWidth+1,violations:(await window.axe.run(document,{runOnly:{type:"tag",values:["wcag2a","wcag2aa","wcag21aa"]}})).violations.map(v=>({id:v.id,impact:v.impact})),links:[...document.querySelectorAll('header nav button')].map(n=>{const r=n.getBoundingClientRect();return {x:r.x,right:r.right,width:r.width,height:r.height}})}));
  check(`Expanded About at ${width}: no page overflow or accessibility violations`,!result.overflow&&!result.violations.length&&result.links.every(r=>r.x>=0&&r.right<=width&&r.width>=40&&r.height>=40));
  if([375,768,1366].includes(width))await page.screenshot({path:`../runs/guide-${width}.png`,fullPage:true});
 }
 await page.setViewport({width:375,height:812});await open("view=how");await page.click('.start-experiment');await page.waitForSelector('.mobile-video video');
 check("Guided links on phones explain the recorded fallback",(await page.$eval('.mobile-video',n=>n.textContent)).includes("does not respond to live controls"));
 await page.setViewport({width:1366,height:768});await open('view=how');await page.focus('header nav button:last-child');await page.keyboard.down('Shift');await page.keyboard.press('Tab');await page.keyboard.up('Shift');await page.keyboard.press('Enter');await page.waitForFunction(()=>document.querySelector('h1')?.textContent==='Robustness');await page.keyboard.press('Tab');
 check("Keyboard navigation leaves About for another result view",new URL(page.url()).searchParams.get('view')==='robustness');
 check("No browser script errors",!report.errors.length);
}catch(error){report.failure=String(error);process.exitCode=1;}finally{await writeFile('../runs/guide-check.json',JSON.stringify(report,null,2)+'\n');await browser.close();console.log(JSON.stringify(report));}
