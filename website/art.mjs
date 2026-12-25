// All of the cover art is vector geometry. Each plane uses the same projection.
export const mark = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40" fill="none">
<path fill="#087569" d="M2 11 20 2l18 9-18 9z"/>
<path fill="#28B49B" d="M2 16.5 20 25l18-8.5V23l-18 9L2 23z"/>
<path stroke="#087569" stroke-width="3.5" stroke-linejoin="round" d="m3 29 17 8 17-8"/></svg>`;

const line = (x,y,u,v,rest='') => `<path d="M${x} ${y}L${u} ${v}" ${rest}/>`;
const dot = (x,y,r,fill,rest='') => `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}" ${rest}/>`;

// Stacked, translucent activation maps. Pale wires indicate the unselected paths.
export function cover() {
  const project = (x,y,z) => [282 + (x-y)*30, 151+(x+y)*13.1-z].map(Math.round);
  const points = [[0,0],[1,2],[3,1],[2,4],[4,3],[4,0],[0,4],[4,4],[2,2]];
  const connections = [[0,1],[0,5],[0,6],[1,6],[1,8],[2,8],[2,5],[2,4],[3,6],[3,8],[3,7],[4,7],[4,8],[4,5],[1,3]];
  const sheet = 'M-147 -5 Q-156 0 -147 5 L-11 65 Q0 70 11 65 L147 5 Q156 0 147 -5 L11 -65 Q0 -70 -11 -65Z';
  function plane(z, index) {
    const pos = points.map(([x,y]) => project(x-2, y-2, z));
    const y = 151-z;
    const color = ['#079684','#21bfa6','#e6fffa'][index];
    let svg = `<g transform="translate(282 ${y})">
      <path d="${sheet}" transform="translate(0 13)" fill="#157867" opacity=".19" filter="url(#soft)"/>
      <path d="${sheet}" transform="translate(0 5)" fill="${color}" stroke="#217e73"/>
      <path d="${sheet}" fill="url(#plate${index})" stroke="#217e73" stroke-width="1.2"/>
      <path d="${sheet}" transform="scale(.966 .94)" fill="none" stroke="white" opacity=".86"/></g>`;
    for (let i=-2; i<=2;i++) {
      for(const a of [0,1]) {
        const p = a ? [i,-2] : [-2,i], q = a ? [i,2] : [2,i];
        svg+=line(...project(...p,z),...project(...q,z),'stroke="#277c71" opacity=".28" stroke-width=".9"');
      }
    }
    for (const [a,b] of connections) svg+=line(...pos[a],...pos[b],`stroke="${index===2?'#126e68':'#eefefa'}" stroke-width="1.6" opacity=".82"`);
    for(const [n,[x,v]] of pos.entries()){
      if(index<2){
        svg+=line(x,v,x,v-62,'stroke="#12665f" stroke-width="1" stroke-dasharray="3 4" opacity=".65"');
      }
      const focus=(n===(index===2?8:index===1?3:4));
      svg+=dot(x,v+2,focus?11:7,'#18554f','opacity=".3" filter="url(#softNode)"');
      svg+=dot(x,v-(focus?6:3),focus?10:6.3,focus?'url(#sun)':n%3===0?'url(#pearl)':'url(#node)',`stroke="${focus?'#ca7925':'#126e68'}" stroke-width="1"`);
    }
    return svg;
  }
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 550 320" fill="none">
  <defs>
    <filter id="soft" x="-1" y="-1" width="3" height="3"><feGaussianBlur stdDeviation="11"/></filter>
    <filter id="softNode"><feGaussianBlur stdDeviation="1.8"/></filter>
    ${[['plate0','#aaf1dd','#36c5ae'],['plate1','#defff1','#83e9d2'],['plate2','#f8fffa','#b5f3e2']].map(([id,a,b])=>`<linearGradient id="${id}" x2="1" y2=".75"><stop stop-color="${a}" stop-opacity=".92"/><stop offset="1" stop-color="${b}" stop-opacity=".82"/></linearGradient>`).join('')}
    ${[['pearl','white','#d9fff8','#75c7b7'],['node','#8af7d4','#13b097','#04605a'],['sun','#fff8c1','#ffd369','#ef952d']].map(([id,a,b,c])=>`<radialGradient id="${id}" cx=".33" cy=".26" r=".78"><stop stop-color="${a}"/><stop offset=".45" stop-color="${b}"/><stop offset="1" stop-color="${c}"/></radialGradient>`).join('')}
    <pattern id="grid" width="48" height="21" patternUnits="userSpaceOnUse"><path d="M0 0 48 21 M48 0 0 21" stroke="#5bb6a0" stroke-width=".75"/></pattern>
    <radialGradient id="fade"><stop offset=".35" stop-color="white"/><stop offset="1" stop-color="white" stop-opacity="0"/></radialGradient>
    <mask id="halo"><rect width="550" height="320" fill="url(#fade)"/></mask>
  </defs>
  <rect width="550" height="320" fill="url(#grid)" mask="url(#halo)" opacity=".6"/>
  <g stroke="#339888" stroke-dasharray="4 5">
    <path d="M46 176 154 223 470 85M82 95 462 261M50 214 420 52M209 38 505 168"/>
    <path d="M130 87V218M433 87V218M282 156V289"/>
  </g>
  ${plane(-64,0)}${plane(0,1)}${plane(64,2)}
  <g stroke="#147a70" stroke-width="1.7">
    <path d="M99 120v12m-6-6h12M471 182v12m-6-6h12M375 278v10m-5-5h10M156 45v10m-5-5h10"/>
  </g>
  ${[[84,191,6],[139,250,5],[392,40,6],[465,88,5],[498,165,4],[199,276,4]].map(([x,y,r],i)=>dot(x,y,r,i%3?'url(#node)':'url(#sun)')).join('')}
  </svg>`;
}

// Small course emblems, in the same order as the eight parts.
export function emblem(id) {
  const strokes = [
    `<path d="M8 6v32h34M13 31 40 11" />${[[14,24],[19,28],[22,17],[28,24],[31,12],[39,19]].map(p=>dot(...p,2.4,'currentColor')).join('')}`,
    [0,1].map(i=>[0,1,2].map(j=>[0,1].map(k=>line(i?24:8,i?8+16*j:15+18*k,i?40:24,i?15+18*k:8+16*j)).join('')).join('')).join('')+
      [[8,15],[8,33],[24,8],[24,24],[24,40],[40,15],[40,33]].map(p=>dot(...p,4,'var(--tile)')).join(''),
    `<path d="M6 12h36M6 24h36M6 36h36"/><rect x="10" y="7" width="8" height="10" rx="2" fill="var(--tile)"/><rect x="29" y="19" width="8" height="10" rx="2" fill="var(--tile)"/><rect x="18" y="31" width="8" height="10" rx="2" fill="var(--tile)"/>`,
    `<path d="M24 5 43 15 24 25 5 15Z M5 24 24 34 43 24M5 33 24 43 43 33"/><path d="M17 15h14m-7-4v8"/>`,
    `<path d="M28 40H8V7h26v9M14 14h13M14 21h6M14 28h4M36 34l6 7"/><circle cx="30" cy="27" r="9"/>`,
    `<rect x="6" y="13" width="36" height="26" rx="8"/><path d="M24 13V6M16 23v3m16-3v3M19 32h10M2 22v7m44-7v7"/>`,
    `<rect x="10" y="10" width="28" height="28" rx="5"/><path d="m26 15-8 11h8l-3 8 8-12h-8Z"/>${[16,24,32].map(x=>`<path d="M${x} 5v5m0 28v5M5 ${x}h5m28 0h5"/>`).join('')}`,
    `<path d="M5 18h38v22H5zM15 18v-6a4 4 0 0 1 4-4h10a4 4 0 0 1 4 4v6M5 26l19 4 19-4M24 26v8"/>`
  ];
  return `<svg aria-hidden="true" viewBox="0 0 48 48" stroke="currentColor" stroke-width="2.4" fill="none" stroke-linecap="round" stroke-linejoin="round">${strokes[id-1]}</svg>`;
}
