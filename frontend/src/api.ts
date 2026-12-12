export interface Game {item_idx:number;parent_asin:string;title:string;item_type:string;platform:string|null;store:string|null;price:number|null;image_url:string|null;rank?:number;score?:number}
export interface Recommendations {source:string;warnings:string[];items:Game[]}
export interface Profile {username:string;has_preferences:boolean;preferences:Game[];limits:{min:number;max:number}}
export interface AuthResponse {token:string;token_type:string;expires_in:number;user:{username:string;has_preferences:boolean}}
export class ApiError extends Error {constructor(message:string,public status:number,public code?:string){super(message)}}
const base=(import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000').replace(/\/$/,'');
async function request<T>(path:string,init?:RequestInit):Promise<T>{
 const res=await fetch(base+path,init);if(!res.ok){const body=await res.json().catch(()=>null);throw new ApiError(body?.detail?.message || (typeof body?.detail==='string'?body.detail:'Request failed ('+res.status+').'),res.status,body?.detail?.code)}return (res.status===204?undefined:await res.json()) as T;
}
const authHeaders=(token:string)=>({Authorization:'Bearer '+token,'Content-Type':'application/json'});
export const api={
 login:(username:string,password:string)=>request<AuthResponse>('/auth/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({username,password})}),
 register:(username:string,password:string)=>request<AuthResponse>('/auth/register',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({username,password})}),
 me:(token:string)=>request<Profile>('/me',{headers:authHeaders(token)}),
 logout:(token:string)=>request<void>('/auth/logout',{method:'POST',headers:authHeaders(token)}),
 savePreferences:(token:string,ids:number[])=>request<unknown>('/me/preferences',{method:'PUT',headers:authHeaders(token),body:JSON.stringify({item_idxs:ids})}),
 myRecommendations:(token:string,signal?:AbortSignal)=>request<Recommendations>('/me/recommendations?k=10',{headers:authHeaders(token),signal}),
 popular:(k=20,signal?:AbortSignal)=>request<Recommendations>('/recommendations/popular?'+new URLSearchParams({k:String(k),games_only:'true'}),{signal}),
 browse:async(signal?:AbortSignal):Promise<Game[]>=>{const r=await fetch(import.meta.env.BASE_URL+'catalog.json',{signal});if(!r.ok)throw new Error('Local catalog is unavailable. Run the catalog build script.');return r.json()},
 search:(q:string,signal?:AbortSignal)=>request<{items:Game[]}>('/items/search?'+new URLSearchParams({q,limit:'30',games_only:'true'}),{signal}),
 detail:(id:number,signal?:AbortSignal)=>request<Game>('/items/'+id,{signal}),
 recommend:(ids:number[],signal?:AbortSignal)=>request<Recommendations>('/recommendations/from-items',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({item_idxs:ids,k:10,dedupe:true,games_only:true}),signal})
};
