import {spawn,execFileSync} from "node:child_process";
import {mkdir,readFile} from "node:fs/promises";
const server=spawn(process.execPath,["node_modules/vite/bin/vite.js","preview","--host","localhost","--port","4173","--strictPort"],{stdio:"ignore"});
const address="http://localhost:4173/cobot-skill-learning/";
try{
 await mkdir("../runs",{recursive:true});let ready=false;
 for(let attempt=0;attempt<60;attempt++){try{if((await fetch(address)).ok){ready=true;break;}}catch{}await new Promise(resolve=>setTimeout(resolve,250));}
 if(!ready)throw Error("The preview server did not start.");
 for(const file of ["scripts/check-live.mjs","scripts/check-layout.mjs","scripts/check-results.mjs","scripts/check-parity.mjs","scripts/check-controls.mjs","scripts/check-legibility.mjs","scripts/check-journey.mjs","scripts/check-guide.mjs","scripts/check-studies.mjs"])execFileSync(process.execPath,[file],{stdio:"inherit",env:{...process.env,SITE_URL:address}});
 execFileSync(process.execPath,["node_modules/lighthouse/cli/index.js",address,"--only-categories=accessibility","--chrome-flags=--headless --no-sandbox --enable-unsafe-swiftshader","--quiet","--output=json","--output-path=../runs/lighthouse.json"],{stdio:"inherit"});
 const report=JSON.parse(await readFile("../runs/lighthouse.json","utf8"));
 if(report.categories.accessibility.score!==1)throw Error("Lighthouse accessibility is below the required score.");
}finally{server.kill();}
