import { useState } from "react";
import { BrandMark, Icon } from "./AppShell.tsx";

const series = (length: number) => Array.from({length}, (_,i)=>i);
const ripple = series(95).map(i => {
  const depth=(i*31%97)/97;
  return {x:800 + Math.sin(i*7.5)*(32+depth*245),y:368+depth*153,w:5+depth*36+(i*13%14)};
});

function Minaret({x,y,k=1}:{x:number;y:number;k?:number}) {
  return <g transform={"translate("+x+" "+y+") scale("+k+")"}>
    <path d="M-9 245L-6 50Q-7 40 0 26Q7 40 6 50L9 245Z"/>
    <path d="M-6 48L0 6L6 48M-8 104L-14 95H14L8 104M-8 70L-12 62H12L8 70"/>
    <path d="M0 10V0M-14 95H14M-12 62H12" stroke="currentColor" strokeWidth="2"/>
    <path d="M-4 90h8m-7-32h6" stroke="#f6be72" strokeWidth="2"/>
    <circle cy="4" r="2.2" fill="#ffd492"/>
  </g>;
}

function Dome({x,y,k=1}:{x:number;y:number;k?:number}) {
  return <g transform={"translate("+x+" "+y+") scale("+k+")"}>
    <path d="M-71 60H71V13H65C65-24 36-44 0-55C-36-44-65-24-65 13H-71Z"/>
    <path d="M0-55Q44-32 44 10M0-55Q-44-32-44 10M-69 14H69" stroke="#719697" opacity=".35" fill="none"/>
    <path d="M0-53V-77" stroke="currentColor" strokeWidth="3"/>
    <path d="M2-90A8 8 0 1 0 8-81A7 7 0 0 1 2-90" fill="#ffd38a"/>
    <circle cy="-64" r="3.6" fill="#f8ce89"/>
    {series(11).map(i=><path key={i} d="M-3 33V24Q0 16 3 24V33Z" fill="#ffd988"
      transform={"translate("+(i*11-55)+" 0)"} opacity={i%3===1?.3:.9}/>)}
  </g>;
}

function Mosque({x,y,k,tone}:{x:number;y:number;k:number;tone:string}) {
  return <g fill={tone} color={tone} transform={"translate("+x+" "+y+") scale("+k+")"}>
    <Minaret x={-145} y={-244}/><Minaret x={145} y={-211} k={.87}/>
    <Minaret x={-93} y={-175} k={.74}/>
    <Dome x={0} y={-94}/><Dome x={-80} y={-58} k={.64}/><Dome x={78} y={-60} k={.67}/>
    <path d="M-169 0V-37H-111V-48H-76V-61H76V-48H111V-37H169V0Z"/>
    {series(15).map(i=><path key={i} d="M-6-4V-21Q-6-26 0-30Q6-26 6-21V-4Z"
      transform={"translate("+(i*21-147)+" 0)"} fill="#fbc87b" opacity={i%4===0?.3:.85}/>)}
  </g>;
}

function Cypress({x,y,h}:{x:number;y:number;h:number}) {
  return <g transform={"translate("+x+" "+y+") scale("+h/100+")"}>
    <path d="M-2 0V-10Q-16-14-10-47L-8-43Q-8-64 0-100Q9-68 8-43L10-46Q16-16 2-10V0Z"/>
  </g>;
}

export function Horizon() {
  return <svg className="horizon" viewBox="0 0 1600 520" preserveAspectRatio="none" aria-hidden="true">
    <defs>
      <linearGradient id="lake" x1="0" y1="0" x2="0" y2="1">
        <stop stopColor="#efb78a"/><stop offset=".27" stopColor="#ac9590"/><stop offset=".62" stopColor="#43717c"/><stop offset="1" stopColor="#123644"/>
      </linearGradient>
      <linearGradient id="shine">
        <stop stopColor="#113746"/><stop offset=".48" stopColor="#113746" stopOpacity="0"/>
        <stop offset=".52" stopColor="#113746" stopOpacity="0"/><stop offset="1" stopColor="#113746"/>
      </linearGradient>
    </defs>
    <g className="bird-flight" stroke="#143543" strokeWidth="2.6" strokeLinecap="round" fill="none">
      <path d="M1080 201q9-2 14 5q3-9 14-11m12 23q6-2 10 4q4-7 11-8m-92-18q6 0 10 5q2-6 8-8"/>
    </g>
    <path fill="#927880" opacity=".55" d="M0 200L165 224L317 272L446 237L570 302L675 281L778 316L847 287L914 304L1100 229L1150 238L1300 177L1600 215V380H0Z"/>
    <path fill="#5c6976" opacity=".8" d="M0 318L207 208L348 278L420 261L590 332L690 313L780 334L916 299L1025 289L1082 267L1210 293L1393 225L1600 202V374H0Z"/>
    <path fill="#395966" d="M0 239Q203 250 352 298T656 353L780 356Q874 328 940 335L1150 294L1360 247L1600 253V372H0Z"/>
    <g fill="#385260">
      <Mosque x={1002} y={356} k={.29} tone="#385260"/>
      <Mosque x={598} y={360} k={.23} tone="#385260"/>
      {series(119).map(i=>{
        const h=12+i*37%22;
        return <g key={i} transform={"translate("+i*14+" "+(374-h)+")"}>
          <rect width={18} height={h}/>
          <rect x={4} y={5} width="3" height="4" fill="#fbd292" opacity={i%3?.88:.2}/>
        </g>;
      })}
    </g>
    <path fill="#203e4a" d="M0 292L280 330L581 364H1112L1400 310L1600 284V370H0Z"/>
    <rect y="368" width="1600" height="152" fill="url(#lake)"/>
    <rect y="368" width="1600" height="152" fill="url(#shine)"/>
    <g fill="#ffe4a8">{ripple.map((r,i)=><rect key={i} x={r.x-r.w/2} y={r.y} width={r.w} height={i%3===0?2.3:1.1} rx="1" style={{animationDelay:-(i%9)*.47+"s"}}/>)}</g>
    <g fill="#132f3b">
      <path d="M0 291Q222 295 411 331L605 388L822 405L0 471Z"/>
      <path d="M1600 229L1320 284L1231 318L1120 345L989 379L917 385L1600 431Z"/>
      <Mosque x={233} y={344} k={1.23} tone="#132f3b"/>
      <Mosque x={1340} y={331} k={.84} tone="#132f3b"/>
      {series(15).map(i=><Cypress key={i} x={1030+i*44} y={375-i*6} h={33+i*37%60}/>)}
      {series(7).map(i=><Cypress key={i} x={404+i*32} y={353+i*5} h={40+i*27%38}/>)}
    </g>
    <g fill="#091f2a">
      <path d="M0 303Q211 354 312 398T641 458L799 520H0ZM1600 317Q1360 378 1270 419L1102 438L891 520H1600Z"/>
      {series(17).map(i=><Cypress key={i} x={i*31-4} y={341+i*6.9} h={i<4?170-i*28:40+i*43%50}/>)}
      {series(15).map(i=><Cypress key={i} x={1605-i*32} y={351+i*7.3} h={i<5?182-i*21:27+i*37%47}/>)}
    </g>
  </svg>;
}

export function Landing() {
  const [still,setStill]=useState(false);
  return <main className={"welcome"+(still?" still":"")}>
    <div className="sky" aria-hidden="true">
      {series(94).map(i=><i key={i} style={{left:(1+Math.abs(Math.sin(i*42.57+3)*1454)%98)+"%",top:(3+Math.abs(Math.cos(i*90.721)*3764)%61)+"%",animationDelay:-(i%13)*.67+"s"}}/>)}
      <div className="crescent"/>
    </div>
    <Horizon/>
    <header className="welcome-nav">
      <div><BrandMark/>Noor-Al-Mushaf</div>
      <a href="#/dashboard">Open dashboard <span aria-hidden="true">↗</span></a>
    </header>
    <div className="invitation">
      <div className="ornament"><span/><BrandMark/><span/></div>
      <h1>Make time for<br/><em>the Quran.</em></h1>
      <p>Read, listen and follow each word as you recite.</p>
      <div className="start-links">
        <a href="#/live"><Icon name="live"/>Start reciting</a>
        <a href="#/reader"><Icon name="reader"/>Open Quran</a>
      </div>
    </div>
    <button type="button" className="motion-toggle" aria-pressed={still} onClick={()=>setStill(!still)}>
      <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><path fill="currentColor" d={still?"M4 3L13 8L4 13Z":"M4 3h3v10H4zm5 0h3v10H9z"}/></svg>
      {still?"Play animation":"Pause animation"}
    </button>
  </main>;
}
