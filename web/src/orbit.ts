import {MathUtils,PerspectiveCamera,Vector3} from "three";

/** Orbit and zoom around a target in a scene with a vertical z axis. */
export class CameraOrbit {
  readonly target=new Vector3();
  enabled=true;
  minDistance=.6;
  maxDistance=3;
  private pointer:{id:number;x:number;y:number;button:number}|undefined;
  private originalTouchAction:string;
  constructor(private camera:PerspectiveCamera,private element:HTMLCanvasElement){
    this.originalTouchAction=element.style.touchAction;element.style.touchAction="none";
    element.addEventListener("pointerdown",this.down);
    element.addEventListener("pointermove",this.move);
    element.addEventListener("pointerup",this.up);
    element.addEventListener("pointercancel",this.up);
    element.addEventListener("lostpointercapture",this.up);
    element.addEventListener("wheel",this.wheel,{passive:false});
    element.addEventListener("contextmenu",this.context);
  }
  private down=(event:PointerEvent)=>{
    if(!this.enabled||this.pointer)return;
    this.pointer={id:event.pointerId,x:event.clientX,y:event.clientY,button:event.button};
    this.element.setPointerCapture(event.pointerId);this.element.focus({preventScroll:true});
  };
  private move=(event:PointerEvent)=>{
    const pointer=this.pointer;if(!pointer||pointer.id!==event.pointerId)return;
    const dx=event.clientX-pointer.x,dy=event.clientY-pointer.y;
    pointer.x=event.clientX;pointer.y=event.clientY;if(!this.enabled)return;
    if(pointer.button===2){
      const scale=2*this.camera.position.distanceTo(this.target)*Math.tan(MathUtils.degToRad(this.camera.fov/2))/this.element.clientHeight;
      const shift=new Vector3().setFromMatrixColumn(this.camera.matrixWorld,0).multiplyScalar(-dx*scale)
        .addScaledVector(new Vector3().setFromMatrixColumn(this.camera.matrixWorld,1),dy*scale);
      this.target.add(shift);this.camera.position.add(shift);
    }else if(pointer.button===1){this.zoom(Math.exp(dy*.01));}
    else{
      const offset=this.camera.position.clone().sub(this.target),radius=offset.length();
      const azimuth=Math.atan2(offset.y,offset.x)-dx*.005;
      const elevation=MathUtils.clamp(Math.asin(offset.z/radius)+dy*.005,-Math.PI/2+.05,Math.PI/2-.05);
      const horizontal=radius*Math.cos(elevation);
      this.camera.position.copy(this.target).add(new Vector3(horizontal*Math.cos(azimuth),horizontal*Math.sin(azimuth),radius*Math.sin(elevation)));
    }
    this.update();
  };
  private zoom(factor:number){
    const offset=this.camera.position.clone().sub(this.target);
    offset.setLength(MathUtils.clamp(offset.length()*factor,this.minDistance,this.maxDistance));
    this.camera.position.copy(this.target).add(offset);this.update();
  }
  private wheel=(event:WheelEvent)=>{if(this.enabled){event.preventDefault();const unit=event.deltaMode===1?16:event.deltaMode===2?this.element.clientHeight:1;this.zoom(Math.exp(event.deltaY*unit*.001));}};
  private up=(event:PointerEvent)=>{if(this.pointer?.id!==event.pointerId)return;this.pointer=undefined;if(this.element.hasPointerCapture(event.pointerId))this.element.releasePointerCapture(event.pointerId);};
  private context=(event:MouseEvent)=>{if(this.enabled)event.preventDefault();};
  update(){this.camera.lookAt(this.target);this.camera.updateMatrixWorld();}
  dispose(){
    this.element.removeEventListener("pointerdown",this.down);this.element.removeEventListener("pointermove",this.move);
    this.element.removeEventListener("pointerup",this.up);this.element.removeEventListener("pointercancel",this.up);
    this.element.removeEventListener("lostpointercapture",this.up);this.element.removeEventListener("wheel",this.wheel);
    this.element.removeEventListener("contextmenu",this.context);this.element.style.touchAction=this.originalTouchAction;
    if(this.pointer&&this.element.hasPointerCapture(this.pointer.id))this.element.releasePointerCapture(this.pointer.id);
    this.pointer=undefined;
  }
}
