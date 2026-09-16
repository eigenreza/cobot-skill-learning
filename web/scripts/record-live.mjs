import puppeteer from "puppeteer-core";
import {writeFile} from "node:fs/promises";
const address=process.env.SITE_URL??"http://localhost:4173/cobot-skill-learning/";
const browser=await puppeteer.launch({executablePath:process.env.CHROME_PATH,headless:true,args:["--enable-unsafe-swiftshader","--disable-background-timer-throttling","--disable-renderer-backgrounding"]});
try{
 const page=await browser.newPage();await page.setViewport({width:1440,height:1050,deviceScaleFactor:1});
 await page.goto(address+"?task=shared&backend=wasm",{waitUntil:"networkidle0"});
 await page.waitForFunction(()=>Number(document.querySelector("canvas")?.dataset.steps)>10,{timeout:60000});
 await page.select("#safety","Barrier");
 const box=await page.$eval(".workspace",node=>{const r=node.getBoundingClientRect();return {x:r.x,y:r.y,width:r.width,height:r.height};});
 const statuses=[];const recorder=await page.screencast({path:"../web/public/media/live.gif",format:"gif",crop:box,scale:.65,fps:10,loop:Infinity,colors:128});
 try{for(let i=0;i<16;i++){await new Promise(resolve=>setTimeout(resolve,500));statuses.push(await page.$eval(".status-bar",node=>node.innerText));}}
 finally{await recorder.stop();}
 await writeFile("../runs/live-recording.json",JSON.stringify({browser:await browser.version(),statuses,frame_rate:10,format:"gif"},null,2)+"\n");
}finally{await browser.close();}
