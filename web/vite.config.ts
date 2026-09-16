import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
export default defineConfig({plugins:[react()],base:"/cobot-skill-learning/",build:{target:"es2022",minify:"terser",terserOptions:{maxWorkers:1,compress:false,mangle:{nth_identifier:{get:(index:number)=>"v"+index}}},rollupOptions:{input:{main:"index.html",measure:"measure.html"}}},
  optimizeDeps:{exclude:["@mujoco/mujoco"]}});
