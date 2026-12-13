import puppeteer from "puppeteer-core";
import {readFile,writeFile} from "node:fs/promises";
import {createRequire} from "node:module";
const require=createRequire(import.meta.url),address=process.env.SITE_URL??"http://localhost:4173/cobot-skill-learning/";
const summary=JSON.parse(await readFile('public/data/summary.json','utf8'));
const browser=await puppeteer.launch({executablePath:process.env.CHROME_PATH,headless:true,args:["--enable-unsafe-swiftshader"]});
const report={checks:[],errors:[]};
try{
 const page=await browser.newPage();page.setDefaultTimeout(30000);page.on('pageerror',e=>report.errors.push(String(e)));
 const check=(label,pass)=>{if(!pass)throw Error(label);report.checks.push(label);};
 const open=async query=>{await page.goto(address+'?'+query,{waitUntil:'domcontentloaded'});await page.waitForSelector('main h1');};
 const table=async label=>page.$$eval(`[aria-label="${label}"] tbody tr`,rows=>rows.map(row=>[...row.children].map(cell=>cell.textContent.trim())));
 const agrees=(text,estimate,scale=100)=>{
  if(estimate.status!=='measured')return text==='Too few';
  const nums=text.match(/-?\d+(?:\.\d+)?/g)?.map(Number);
  return nums?.length===3&&['mean','low','high'].every((key,i)=>Math.abs(nums[i]-scale*estimate[key])<=.050001);
 };
 const axe=await readFile(require.resolve('axe-core/axe.min.js'),'utf8');
 const noisy=summary.extensions?.noisy_experts;
 if(noisy){
  for(const width of [375,768,1366]){
   await page.setViewport({width,height:900});await open('view=robustness');await page.waitForSelector('.noisy-results');
   for(const count of [50,200]){
    await page.$$eval('[aria-label="Noisy demonstration count"] button',(nodes,count)=>nodes.find(n=>Number(n.textContent)===count).click(),count);
    await page.waitForFunction(count=>document.querySelector('[aria-label="Noisy demonstration count"] [aria-pressed="true"]')?.textContent===String(count),{},count);
    check(`${width}px, ${count}: the comparison address retains the data count`,new URL(page.url()).searchParams.get('demonstrations')===String(count));
    const expected=noisy.comparisons.filter(row=>row.count===count),normal=expected.filter(row=>!['barrier','path'].includes(row.condition)),safety=expected.filter(row=>['barrier','path'].includes(row.condition));
    const actual=await table('Noisy training across every perturbation');
    check(`${width}px, ${count} demonstrations: all perturbation estimates and paired intervals match records`,actual.length===normal.length&&actual.every((row,i)=>agrees(row[1],normal[i].original.success)&&agrees(row[2],normal[i].noisy.success)&&agrees(row[3],normal[i].paired_difference.success)));
    const safetyRows=await table('Noisy training safety outcomes at 15 seconds');
    check(`${width}px, ${count}: both primary safety cells match records`,safetyRows.length===2&&safetyRows.every((row,i)=>agrees(row[1],safety[i].original.success)&&agrees(row[2],safety[i].noisy.success)&&agrees(row[3],safety[i].paired_difference.success)&&agrees(row[4],safety[i].original.violation)&&agrees(row[5],safety[i].noisy.violation)));
   }
   await page.$eval('.noisy-results details',n=>{n.open=true;});await page.addScriptTag({content:axe});
   const layout=await page.evaluate(async()=>({overflow:document.documentElement.scrollWidth>innerWidth+1,chartWidth:document.querySelector('.noisy-results svg').getBoundingClientRect().width,minTextSize:Math.min(...[...document.querySelectorAll('.noisy-results svg text')].map(n=>parseFloat(getComputedStyle(n).fontSize)*Math.hypot(n.getScreenCTM().a,n.getScreenCTM().b))),violations:(await window.axe.run(document,{runOnly:{type:'tag',values:['wcag2a','wcag2aa','wcag21aa']}})).violations.map(v=>v.id)}));
   check(`${width}px: expanded recovery results remain accessible, labels readable and page contained`,!layout.overflow&&layout.chartWidth>=659&&layout.minTextSize>=12.9&&!layout.violations.length);
  }
  await open('view=robustness&demonstrations=200');await page.waitForSelector('.noisy-results');
  check('A shared comparison link opens the requested 200-demonstration result',await page.$eval('[aria-label="Noisy demonstration count"] [aria-pressed="true"]',n=>n.textContent)==='200');
  await page.$$eval('nav[aria-label="Main navigation"] button',nodes=>nodes.find(n=>n.textContent==='About').click());await page.waitForSelector('.guide-section');await page.goBack();
  await page.waitForSelector('.noisy-results');
  check('Back restores the shared data count',await page.$eval('[aria-label="Noisy demonstration count"] [aria-pressed="true"]',n=>n.textContent)==='200');
  await page.setViewport({width:1366,height:900});await open('view=live&task=push&play=0&backend=wasm');await page.waitForSelector('canvas[data-policy]');
  check('ACT remains the initial Push policy',await page.$eval('#policy',n=>n.value)==='act');
  await open('view=robustness');await page.waitForSelector('.noisy-results a[href*="policy=flow-noisy"]');await page.click('.noisy-results a[href*="policy=flow-noisy"]');
  await page.waitForFunction(()=>document.querySelector('canvas')?.dataset.policy==='flow-noisy'&&!document.querySelector('.workspace-loading'));
  check('Recovery link loads the selected model paused',await page.$('[aria-label="Play simulation"]')!==null&&await page.$eval('canvas',n=>Number(n.dataset.steps))===0);
  check('Noisy Flow supports real-time chunking without borrowing standard Flow calibration',await page.evaluate(()=>!document.querySelector('#scheme option[value="rtc"]').disabled&&['Failure monitor','Doubt gauge'].every(text=>{const label=[...document.querySelectorAll('label')].find(n=>n.textContent.trim()===text);return label.querySelector('input').disabled&&!label.querySelector('input').checked;})));
  await page.click('#timing-options>summary');
  await page.select('#scheme','rtc');await page.click('[aria-label="Play simulation"]');await page.waitForFunction(()=>Number(document.querySelector('canvas')?.dataset.steps)>12);
  check('Noisy Flow advances the live physics with real-time chunking',true);await page.click('[aria-label="Pause simulation"]');
  await page.select('#task','insert');await page.waitForFunction(()=>document.querySelector('canvas')?.dataset.task==='insert'&&!document.querySelector('.workspace-loading'));
  check('Noisy Push option is not offered for insertion',await page.$('#policy option[value="flow-noisy"]')===null);
  await page.setViewport({width:375,height:812});await open('view=live&task=push&policy=flow-noisy&play=0');await page.waitForSelector('.mobile-video video');
  check('Phone fallback identifies its original policy recording',await page.$eval('.mobile-video',n=>n.textContent.includes('This recording shows original Flow.')));
 }
 if(summary.extensions?.integer_arithmetic){
  await page.setViewport({width:1366,height:900});await open('view=speed&speed=hardware');await page.waitForSelector('[aria-label="Integer arithmetic outcomes"]');await page.$$eval('details',nodes=>nodes.forEach(n=>{n.open=true;}));
  const rows=await table('Integer arithmetic outcomes'),storage=await table('Integer storage and arithmetic'),expected=summary.extensions.integer_arithmetic.comparisons;
  check('Both integer outcomes preserve selection decisions and paired frozen intervals',rows.length===expected.length&&rows.every((row,i)=>Number(row[1])===expected[i].selection.bits&&row[3]===(expected[i].selection.within_margin?'Yes':'No')&&agrees(row[4],expected[i].float.success)&&agrees(row[5],expected[i].integer.success)&&agrees(row[6],expected[i].paired_difference.success)));
  check('Packed weight memory and operation counts match measured integer graphs',storage.length===expected.length&&storage.every((row,i)=>Math.abs(Number(row[1])*1000-expected[i].precision.packed_weight_bytes)<.001&&Number(row[3].replaceAll(',',''))===expected[i].precision.macs_per_chunk));
 }
 if(summary.extensions?.camera_recipe){
  for(const view of ['learning','robustness'])for(const width of [375,768,1366]){
   await page.setViewport({width,height:900});await open(`view=${view}&task=push`);await page.waitForSelector('[aria-label="Camera recipe and camera shifts"]');
   const rows=await table('Camera recipe and camera shifts'),expected=summary.extensions.camera_recipe.comparisons;
   check(`${view} at ${width}px: all camera shifts preserve paired outcome intervals`,rows.length===expected.length&&rows.every((row,i)=>Number(row[0])===expected[i].camera_shift_m&&agrees(row[1],expected[i].original.success)&&agrees(row[2],expected[i].reference.success)&&agrees(row[3],expected[i].paired_difference.success)));
   await page.$eval('.camera-results details',n=>{n.open=true;});await page.addScriptTag({content:axe});
   check(`${view} at ${width}px: camera comparison remains accessible and contained`,await page.evaluate(async()=>document.documentElement.scrollWidth<=innerWidth+1&&(await window.axe.run(document,{runOnly:{type:'tag',values:['wcag2a','wcag2aa','wcag21aa']}})).violations.length===0));
  }
 }
 check('No browser script errors',report.errors.length===0);
}catch(error){report.failure=String(error);process.exitCode=1;}
finally{await browser.close();await writeFile('../runs/studies-check.json',JSON.stringify(report,null,2)+'\n');console.log(JSON.stringify(report));}
