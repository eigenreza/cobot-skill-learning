import * as THREE from "three";
import {CameraOrbit} from "./orbit";
import {Physics} from "./physics";
import {cameraFrame} from "./legibility";

export class RobotScene {
  frames=0;
  readonly scene=new THREE.Scene();
  readonly camera=new THREE.PerspectiveCamera(42,1,.01,20);
  readonly renderer:THREE.WebGLRenderer;
  readonly controls:CameraOrbit;
  readonly meshes:THREE.Mesh[]=[];
  readonly paths=new THREE.Group();
  readonly bubble=new THREE.Group();
  readonly bubbleMeshes:{mesh:THREE.Mesh;geometry:number}[]=[];
  readonly resize:ResizeObserver;
  private frame=0;
  private drag:{kind:string;body:number;point:THREE.Vector3;origin:number[]}|undefined;
  private hole:THREE.Mesh|undefined;
  private view:"default"|"top"="default";
  private ray=new THREE.Raycaster();
  private plane=new THREE.Plane(new THREE.Vector3(0,0,1),-.025);
  private disposed=false;
  private forceTimer:number|undefined;
  constructor(readonly container:HTMLElement,readonly physics:Physics,readonly onHumanInteraction=()=>{}) {
    this.scene.background=new THREE.Color("#eef2f5");
    this.renderer=new THREE.WebGLRenderer({antialias:true});
    this.renderer.setPixelRatio(Math.min(devicePixelRatio,2));
    this.renderer.shadowMap.enabled=true;this.renderer.shadowMap.type=THREE.PCFSoftShadowMap;
    this.renderer.outputColorSpace=THREE.SRGBColorSpace;
    this.renderer.domElement.setAttribute("aria-label","Robot workspace. Use arrow keys to move the object; hold Control to move the hand; hold Shift to push the arm.");
    this.renderer.domElement.tabIndex=0;container.append(this.renderer.domElement);
    this.camera.up.set(0,0,1);
    this.controls=new CameraOrbit(this.camera,this.renderer.domElement);
    this.controls.minDistance=.3;this.controls.maxDistance=4;
    this.scene.add(new THREE.HemisphereLight(0xffffff,0x6c7d89,2.2));
    const light=new THREE.DirectionalLight(0xffffff,3.0);light.position.set(.5,-.8,2.5);light.castShadow=true;
    light.shadow.mapSize.set(1024,1024);light.shadow.camera.left=-1;light.shadow.camera.right=1;
    light.shadow.camera.top=1;light.shadow.camera.bottom=-1;light.shadow.bias=-.0005;
    this.scene.add(light);
    this.scene.add(this.paths,this.bubble);
    this.buildGeometry();
    this.resize=new ResizeObserver(()=>this.fit());this.resize.observe(container);this.fit();this.resetView();
    document.addEventListener("visibilitychange",this.visibility);
    const canvas=this.renderer.domElement;
    canvas.addEventListener("pointerdown",this.down);
    canvas.addEventListener("pointermove",this.move);
    canvas.addEventListener("pointerup",this.up);
    canvas.addEventListener("pointercancel",this.up);
    canvas.addEventListener("lostpointercapture",this.up);
    canvas.addEventListener("keydown",this.key);
    this.draw();
    performance.mark("scene-ready");
  }
  private buildGeometry() {
    const {model}=this.physics;
    for(let i=0;i<model.ngeom;i++) {
      const size=Array.from(model.geom_size.slice(i*3,i*3+3)) as number[];
      let geometry:THREE.BufferGeometry;
      switch(model.geom_type[i]) {
        case 0:geometry=new THREE.PlaneGeometry(size[0]*2,size[1]*2);break;
        case 2:geometry=new THREE.SphereGeometry(size[0],20,12);break;
        case 3:geometry=new THREE.CapsuleGeometry(size[0],size[1]*2,6,16);geometry.rotateX(Math.PI/2);break;
        case 4:geometry=new THREE.SphereGeometry(1,20,12);geometry.scale(...size as [number,number,number]);break;
        case 5:geometry=new THREE.CylinderGeometry(size[0],size[0],size[1]*2,24);geometry.rotateX(Math.PI/2);break;
        case 6:geometry=new THREE.BoxGeometry(size[0]*2,size[1]*2,size[2]*2);break;
        case 7:{
          const id=model.geom_dataid[i],v=model.mesh_vertadr[id],f=model.mesh_faceadr[id];
          geometry=new THREE.BufferGeometry();
          geometry.setAttribute("position",new THREE.Float32BufferAttribute(model.mesh_vert.slice(v*3,(v+model.mesh_vertnum[id])*3),3));
          geometry.setIndex(Array.from(model.mesh_face.slice(f*3,(f+model.mesh_facenum[id])*3)) as number[]);
          geometry.computeVertexNormals();break;
        }
        default:geometry=new THREE.SphereGeometry(.01);
      }
      const rgba=Array.from(model.geom_rgba.slice(i*4,i*4+4)) as number[];
      const material=new THREE.MeshStandardMaterial({color:new THREE.Color(rgba[0],rgba[1],rgba[2]),roughness:.65,metalness:.08,
        transparent:rgba[3]<1,opacity:rgba[3],depthWrite:rgba[3]>=1});
      const mesh:THREE.Mesh=new THREE.Mesh(geometry,material);mesh.castShadow=rgba[3]>=1;mesh.receiveShadow=true;
      const body=model.geom_bodyid[i];
      const human=model.body_mocapid[body]===this.physics.humanId;
      const object=body===this.physics.objectId && this.physics.task==="push";
      const fixture=model.body_mocapid[body]===this.physics.goalId && this.physics.task==="insert";
      const target=model.body_mocapid[body]===this.physics.goalId && this.physics.task==="push";
      const name=this.physics.mj.mj_id2name(model,this.physics.mj.mjtObj.mjOBJ_GEOM.value,i);
      if(object)material.color.setHex(0x244cad);
      if(human)material.color.setHex(name==="human_hand"?0xa65d36:0x344d72);
      if(target){
        material.dispose();mesh.material=new THREE.MeshBasicMaterial({color:0x078a43,transparent:true,opacity:.72,depthWrite:false,polygonOffset:true,polygonOffsetFactor:-1,polygonOffsetUnits:-1});
        mesh.receiveShadow=false;
      }
      if(human){
        const protection=new THREE.CapsuleGeometry(size[0]+.04,size[1]*2,6,24);protection.rotateX(Math.PI/2);
        const shell=new THREE.Mesh(protection,new THREE.MeshBasicMaterial({color:0x16808a,transparent:true,opacity:.10,depthWrite:false}));
        this.bubble.add(shell);this.bubbleMeshes.push({mesh:shell,geometry:i});
      }
      mesh.userData={body,target,kind:human?"human":object||fixture?"object":"robot"};
      this.meshes.push(mesh);this.scene.add(mesh);
    }
    if(this.physics.task==="insert"){
      const outline=new THREE.Shape();outline.moveTo(-.017,-.017);outline.lineTo(.017,-.017);outline.lineTo(.017,.017);outline.lineTo(-.017,.017);outline.closePath();
      const opening=new THREE.Path();opening.moveTo(-.01,-.01);opening.lineTo(-.01,.01);opening.lineTo(.01,.01);opening.lineTo(.01,-.01);opening.closePath();outline.holes.push(opening);
      this.hole=new THREE.Mesh(new THREE.ShapeGeometry(outline),new THREE.MeshBasicMaterial({color:0x078a43,side:THREE.DoubleSide}));this.scene.add(this.hole);
    }
  }
  private fit=()=>{
    const width=this.container.clientWidth,height=this.container.clientHeight;
    this.renderer.setSize(width,height);this.camera.aspect=width/height;this.camera.updateProjectionMatrix();
  };
  private point(event:PointerEvent):THREE.Vector3|null {
    const box=this.renderer.domElement.getBoundingClientRect();
    const xy=new THREE.Vector2((event.clientX-box.left)/box.width*2-1,-(event.clientY-box.top)/box.height*2+1);
    this.ray.setFromCamera(xy,this.camera);
    return this.ray.ray.intersectPlane(this.plane,new THREE.Vector3());
  }
  private down=(event:PointerEvent)=>{
    const point=this.point(event);const hit=this.ray.intersectObjects(this.meshes)[0];
    if(!point||(!hit&&!event.ctrlKey)) return;
    const {kind,body}=event.ctrlKey?{kind:"human",body:0}:hit!.object.userData;
    if(kind==="robot"&&!event.shiftKey) return;
    const origin=kind==="human"?Array.from(this.physics.data.mocap_pos.slice(this.physics.humanId*3,this.physics.humanId*3+3)) as number[]:this.physics.task==="insert"?this.physics.goal:this.physics.object;
    this.drag={kind,body,point,origin};this.controls.enabled=false;this.renderer.domElement.setPointerCapture(event.pointerId);
  };
  private move=(event:PointerEvent)=>{
    if(!this.drag) return;
    const point=this.point(event);if(!point) return;
    if(this.drag.kind==="robot") {
      const offset=this.drag.body*6;
      this.physics.data.xfrc_applied[offset]=(point.x-this.drag.point.x)*100;
      this.physics.data.xfrc_applied[offset+1]=(point.y-this.drag.point.y)*100;
    } else {
      this.physics.move(this.drag.kind,this.drag.origin[0]+point.x-this.drag.point.x,this.drag.origin[1]+point.y-this.drag.point.y);
      if(this.drag.kind==="human")this.onHumanInteraction();
    }
  };
  private up=()=>{this.drag=undefined;this.controls.enabled=true;this.physics.data.xfrc_applied.fill(0);};
  private key=(event:KeyboardEvent)=>{
    if(!["ArrowLeft","ArrowRight","ArrowUp","ArrowDown"].includes(event.key)) return;
    event.preventDefault();
    if(event.shiftKey){
      const body=this.physics.model.site_bodyid[this.physics.tipId],offset=body*6;
      this.physics.data.xfrc_applied[offset]=event.key==="ArrowRight"?3:event.key==="ArrowLeft"?-3:0;
      this.physics.data.xfrc_applied[offset+1]=event.key==="ArrowUp"?3:event.key==="ArrowDown"?-3:0;
      clearTimeout(this.forceTimer);this.forceTimer=window.setTimeout(()=>this.physics.data.xfrc_applied.fill(0),200);
      return;
    }
    const human=event.ctrlKey;if(human)this.onHumanInteraction();
    const pos=human?Array.from(this.physics.data.mocap_pos.slice(this.physics.humanId*3,this.physics.humanId*3+3)) as number[]:this.physics.object;
    pos[0]+=event.key==="ArrowRight"?.01:event.key==="ArrowLeft"?-.01:0;
    pos[1]+=event.key==="ArrowUp"?.01:event.key==="ArrowDown"?-.01:0;
    this.physics.move(human?"human":"object",pos[0],pos[1]);
  };
  showPaths(chunks:number[][][],color=0x008267) {
    this.renderer.domElement.dataset.pathCount=String(chunks.length);
    for(const child of [...this.paths.children]) {
      const line=child as THREE.Line;line.geometry.dispose();(line.material as THREE.Material).dispose();this.paths.remove(child);
    }
    chunks.forEach((chunk,index)=>{
      const tip=this.physics.tip;let point=new THREE.Vector3(...tip as [number,number,number]);const points=[point.clone()];
      for(const action of chunk) {point=point.clone().add(new THREE.Vector3(...action.map(v=>v*.15*.05) as [number,number,number]));points.push(point);}
      const line=new THREE.Line(new THREE.BufferGeometry().setFromPoints(points),new THREE.LineBasicMaterial({color,transparent:true,opacity:index===0?.95:.22}));
      this.paths.add(line);
    });
  }
  safetyColor(distance:number){
    this.bubbleMeshes.forEach(({mesh})=>(mesh.material as THREE.MeshBasicMaterial).color.setHex(distance<.04?0xb53b37:distance<.12?0xae7400:0x16808a));
  }
  tipScreen(){
    const tip=new THREE.Vector3(...this.physics.tip as [number,number,number]).project(this.camera);
    return {x:Math.max(12,Math.min(this.container.clientWidth-145,(tip.x+1)*this.container.clientWidth/2+18)),
      y:Math.max(55,Math.min(this.container.clientHeight-140,(1-tip.y)*this.container.clientHeight/2-130))};
  }
  humanScreen(){
    const offset=this.physics.humanId*3;
    const hand=new THREE.Vector3(this.physics.data.mocap_pos[offset],this.physics.data.mocap_pos[offset+1]+.05,this.physics.data.mocap_pos[offset+2]).project(this.camera);
    return {visible:Math.abs(hand.x)<=1&&Math.abs(hand.y)<=1&&Math.abs(hand.z)<=1,x:Math.max(12,Math.min(this.container.clientWidth-180,(hand.x+1)*this.container.clientWidth/2-80)),
      y:Math.max(110,Math.min(this.container.clientHeight-140,(1-hand.y)*this.container.clientHeight/2+25))};
  }
  resetView(top=false){
    this.view=top?"top":"default";
    const frame=cameraFrame(this.physics.task,this.camera.aspect,top);
    this.camera.position.set(...frame.position);this.camera.up.set(...frame.up);this.camera.fov=frame.fov;
    this.controls.target.set(...frame.target);this.camera.updateProjectionMatrix();this.controls.update();
    this.renderer.domElement.dataset.view=this.view;
  }
  private visibility=()=>{cancelAnimationFrame(this.frame);if(!document.hidden)this.draw();};
  private draw=()=>{
    if(this.disposed||document.hidden)return;
    this.frames++;
    this.renderer.domElement.dataset.tip=this.physics.tip.join(",");
    this.renderer.domElement.dataset.steps=String(this.physics.steps);
    const data=this.physics.data;
    const matrix=new THREE.Matrix4();
    this.meshes.forEach((mesh,i)=>{
      mesh.position.fromArray(data.geom_xpos,i*3);if(mesh.userData.target)mesh.position.z+=.001;const r=data.geom_xmat.slice(i*9,i*9+9);
      matrix.set(r[0],r[1],r[2],0,r[3],r[4],r[5],0,r[6],r[7],r[8],0,0,0,0,1);mesh.quaternion.setFromRotationMatrix(matrix);
    });
    this.bubbleMeshes.forEach(({mesh,geometry:i})=>{
      mesh.position.fromArray(data.geom_xpos,i*3);if(mesh.userData.target)mesh.position.z+=.001;const r=data.geom_xmat.slice(i*9,i*9+9);
      matrix.set(r[0],r[1],r[2],0,r[3],r[4],r[5],0,r[6],r[7],r[8],0,0,0,0,1);mesh.quaternion.setFromRotationMatrix(matrix);
    });
    if(this.hole)this.hole.position.set(this.physics.goal[0],this.physics.goal[1],this.physics.goal[2]+.001);
    this.controls.update();
    const canvas=this.renderer.domElement;
    const projected=(point:THREE.Vector3)=>{const value=point.clone().project(this.camera);return [(value.x+1)*canvas.clientWidth/2,(1-value.y)*canvas.clientHeight/2];};
    canvas.dataset.frames=String(this.frames);canvas.dataset.yaw=String(this.physics.yaw);canvas.dataset.success=String(this.physics.success());
    canvas.dataset.object=this.physics.object.join(",");canvas.dataset.goal=this.physics.goal.join(",");
    canvas.dataset.hand=Array.from(data.mocap_pos.slice(this.physics.humanId*3,this.physics.humanId*3+3)).join(",");
    canvas.dataset.handTarget=this.physics.humanTarget?.join(",")??"";
    canvas.dataset.force=String(Math.hypot(...Array.from(data.xfrc_applied) as number[]));
    canvas.dataset.camera=this.camera.position.toArray().join(",");
    canvas.dataset.targets=JSON.stringify(this.meshes.filter(mesh=>mesh.userData.kind!=="robot"||mesh.userData.body>0).map(mesh=>({kind:mesh.userData.kind,point:projected(mesh.position)})));
    this.renderer.render(this.scene,this.camera);this.frame=requestAnimationFrame(this.draw);
  };
  dispose(){this.disposed=true;document.removeEventListener("visibilitychange",this.visibility);
    if(this.hole){this.hole.geometry.dispose();(this.hole.material as THREE.Material).dispose();}clearTimeout(this.forceTimer);cancelAnimationFrame(this.frame);this.resize.disconnect();this.controls.dispose();
    this.meshes.forEach(mesh=>{mesh.geometry.dispose();(mesh.material as THREE.Material).dispose();});
    this.bubbleMeshes.forEach(({mesh})=>{mesh.geometry.dispose();(mesh.material as THREE.Material).dispose();});
    this.showPaths([]);this.renderer.dispose();this.renderer.domElement.remove();}
}
