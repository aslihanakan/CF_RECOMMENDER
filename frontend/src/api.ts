export interface Game {item_idx:number;parent_asin:string;title:string;item_type:string;platform:string|null;store:string|null;price:number|null;image_url:string|null;rank?:number;score?:number}
export interface Recommendations {source:string;warnings:string[];items:Game[]}
const base=(import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000').replace(/\/$/,'');
async function request<T>(path:string,init?:RequestInit):Promise<T>{
 const res=await fetch(base+path,init);if(!res.ok)throw new Error('Request failed ('+res.status+'). Please try again.');return res.json() as Promise<T>;
}
export const api={
 popular:()=>request<Recommendations>('/recommendations/popular?k=10&games_only=true'),
 search:(q:string,signal?:AbortSignal)=>request<{items:Game[]}>('/items/search?'+new URLSearchParams({q,limit:'30',games_only:'true'}),{signal}),
 detail:(id:number,signal?:AbortSignal)=>request<Game>('/items/'+id,{signal}),
 recommend:(ids:number[],signal?:AbortSignal)=>request<Recommendations>('/recommendations/from-items',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({item_idxs:ids,k:10,dedupe:true,games_only:true}),signal})
};
