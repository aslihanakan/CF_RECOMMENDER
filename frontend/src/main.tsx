import {useEffect,useState,createContext,useContext} from 'react';
import {createRoot} from 'react-dom/client';
import {BrowserRouter,Routes,Route,Link,NavLink,useParams,useLocation} from 'react-router-dom';
import {Gamepad2,Search,Sparkles,ArrowRight,Check,Plus,X,ArrowLeft,AlertCircle,Compass,Monitor,Layers,SlidersHorizontal,Heart,ChevronRight,CheckCircle2} from 'lucide-react';
import {api,type Game,type Recommendations} from './api';
import './style.css';

type Pref={games:Game[];toggle:(g:Game)=>void};
const PreferencesContext=createContext<Pref>({games:[],toggle:()=>{}});
function useLoad<T>(fn:(signal:AbortSignal)=>Promise<T>,deps:unknown[]){
  const [data,setData]=useState<T>();const [error,setError]=useState('');const [loading,setLoading]=useState(true);const [retry,setRetry]=useState(0);
  useEffect(()=>{const c=new AbortController();setLoading(true);setError('');setData(undefined);
    fn(c.signal).then(d=>{if(!c.signal.aborted)setData(d)}).catch(e=>{if(!c.signal.aborted)setError(e instanceof Error?e.message:'Unable to connect to server.')}).finally(()=>{if(!c.signal.aborted)setLoading(false)});
    return()=>c.abort();
  },[...deps,retry]);
  return {data,error,loading,retry:()=>setRetry(x=>x+1)};
}
function Cover({game}:{game:Game}){
  const [failed,fail]=useState(false);
  useEffect(()=>fail(false),[game.image_url]);
  return <div className="cover">{game.image_url&&!failed?<img src={game.image_url} alt={game.title} loading="lazy" onError={()=>fail(true)}/>:<div className="cover-fallback"><Gamepad2 size={36}/><span>Cover unavailable</span></div>}</div>;
}
const price=(p:number|null)=>p==null?'Price unavailable':new Intl.NumberFormat('en-US',{style:'currency',currency:'USD'}).format(p);
function Platform({game}:{game:Game}){return <span className="platform"><Monitor size={13}/>{game.platform||'Platform unavailable'}</span>}
function Card({game,select=false}:{game:Game;select?:boolean}){
  const {games,toggle}=useContext(PreferencesContext);const chosen=games.some(g=>g.item_idx===game.item_idx);
  return <article className={'game-card '+(chosen&&select?'selected':'')}>
    <Link className="card-link" to={'/games/'+game.item_idx} aria-label={'View '+game.title}>
      <div className="card-media"><Cover game={game}/>{game.rank!=null&&<span className="rank">#{game.rank}</span>}{chosen&&select&&<span className="chosen-badge"><Check size={15}/></span>}</div>
      <div className="card-copy"><Platform game={game}/><h3 title={game.title}>{game.title}</h3><p>{game.store||'Publisher unavailable'}</p><div className="card-bottom"><strong>{price(game.price)}</strong><span className="card-arrow"><ArrowRight size={16}/></span></div></div>
    </Link>
    {select&&<button className={'select-button '+(chosen?'is-selected':'')} disabled={!chosen&&games.length>=5} aria-pressed={chosen} onClick={()=>toggle(game)}>{chosen?<Check size={16}/>:<Plus size={16}/>} {chosen?'Selected':'Select game'}</button>}
  </article>;
}
function State({loading,error,retry,empty}:{loading:boolean;error:string;retry:()=>void;empty?:boolean}){
  if(loading)return <div className="grid" aria-label="Loading games" aria-busy="true">{Array.from({length:5},(_,i)=><div className="skeleton" key={i}/>)}</div>;
  if(error)return <div className="state" role="alert"><div className="state-icon"><AlertCircle/></div><h3>Something went wrong</h3><p>{error==='Failed to fetch'?'Could not connect to the game server. Make sure the backend is running.':error}</p><button onClick={retry}>Try again</button></div>;
  if(empty)return <div className="state"><div className="state-icon"><Search/></div><h3>No games found</h3><p>Try another title or a shorter search term.</p></div>;
  return null;
}
function SectionHead({title,subtitle,children}:{title:string;subtitle?:string;children?:React.ReactNode}){return <div className="section-head"><div><h2>{title}</h2>{subtitle&&<p>{subtitle}</p>}</div>{children}</div>}
function Home(){
  const q=useLoad(()=>api.popular(),[]);const featured=q.data?.items.filter(g=>g.image_url).slice(0,3)||[];
  return <><section className="hero">
    <div className="hero-copy"><span className="eyebrow pill"><Sparkles size={15}/> PERSONALIZED GAME DISCOVERY</span><h1>Find your next<br/><em>favorite game.</em></h1><p>Choose games you love. Discover new worlds with recommendations tailored to your taste.</p><div className="actions"><Link className="button" to="/preferences">Get recommendations <ArrowRight size={18}/></Link><Link className="button secondary" to="/explore">Explore catalog <Compass size={17}/></Link></div><div className="hero-note"><CheckCircle2 size={16}/> No account needed to get started</div></div>
    <div className="hero-art" aria-label="Featured game covers"><div className="orb"/><div className="orbit orbit-a"/><div className="orbit orbit-b"/><div className="art-stars">✦</div>{featured.length===3?<div className="hero-stack">{featured.map((g,i)=><Link key={g.item_idx} className={'hero-cover hero-cover-'+i} to={'/games/'+g.item_idx} aria-label={g.title}><Cover game={g}/></Link>)}</div>:<div className="hero-controller"><Gamepad2 size={112}/></div>}<div className="art-label"><Sparkles size={15}/> YOUR NEXT ADVENTURE</div></div>
  </section><section><SectionHead title="Popular right now" subtitle="Discover popular games in our catalog."><Link to="/explore" className="quiet">Explore games <ArrowRight size={16}/></Link></SectionHead><State {...q} empty={!q.data?.items.length}/><div className="grid">{q.data?.items.slice(0,5).map(g=><Card key={g.item_idx} game={g}/>)}</div></section>
  <section><SectionHead title="How it works" subtitle="Three simple steps to your next favorite game."/><div className="steps">{[{icon:Heart,title:'Pick your favorites',desc:'Select 3–5 games you already enjoy.'},{icon:Sparkles,title:'Find your matches',desc:'Get personalized recommendations.'},{icon:Compass,title:'Discover something new',desc:'Explore up to ten ranked games.'}].map((s,i)=><div key={s.title}><div className="step-top"><span className="step-icon"><s.icon size={23}/></span><span className="step-number">0{i+1}</span></div><h3>{s.title}</h3><p>{s.desc}</p></div>)}</div></section></>;
}
function SelectionPanel(){
 const {games,toggle}=useContext(PreferencesContext);return <aside className="selection-panel"><div className="panel-kicker"><Heart size={15}/> YOUR GAME TASTE</div><h2>Your selections</h2><div className="panel-count"><span><b>{games.length}</b> / 5 selected</span><span className="accent">{games.length>=3?'Ready':'Choose 3–5'}</span></div><div className="progress" role="progressbar" aria-label="Selected games" aria-valuemin={0} aria-valuemax={5} aria-valuenow={games.length}><div style={{width:games.length/5*100+'%'}}/></div>
 <div className="chosen-list">{games.map(g=><div className="chosen" key={g.item_idx}><Cover game={g}/><span>{g.title}</span><button className="icon" onClick={()=>toggle(g)} aria-label={'Remove '+g.title}><X size={18}/></button></div>)}{Array.from({length:Math.max(0,3-games.length)},(_,i)=><div className="empty-slot" key={i}><Plus size={16}/> Add a favorite game</div>)}</div>
 <p className="panel-help">{games.length<3?'Select at least 3 games to unlock recommendations.':games.length===5?'Your selection is full. You’re ready to go!':'Ready! You can add up to 5 games.'}</p>{games.length>=3?<Link className="button full" to="/recommendations">Get recommendations <ArrowRight size={16}/></Link>:<button className="full" disabled>Get recommendations <ArrowRight size={16}/></button>}</aside>;
}
function Catalog({select=false}:{select?:boolean}){
  const [query,setQuery]=useState('');const [term,setTerm]=useState('');useEffect(()=>{const timer=setTimeout(()=>setTerm(query.trim()),300);return()=>clearTimeout(timer)},[query]);
  const q=useLoad(s=>term.length>=2?api.search(term,s):api.popular(),[term]);
  return <><div className="page-heading"><span className="eyebrow">{select?<Heart size={15}/>:<Compass size={15}/>} {select?'YOUR GAME TASTE':'EXPLORE THE CATALOG'}</span><h1 className="page-title">{select?'Pick your favorites':'Discover your next game'}</h1><p className="lead">{select?'Choose 3–5 games you enjoy. We’ll use them to find your next favorites.':'Search by title and find something worth playing.'}</p></div>
  <div className="search"><Search size={22}/><input aria-label="Search games" value={query} onChange={e=>setQuery(e.target.value)} placeholder="Search games by title…"/>{query&&<button className="icon" onClick={()=>{setQuery('');setTerm('')}} aria-label="Clear search"><X/></button>}</div>
  <div className={select?'selection-layout':''}><div><SectionHead title={term.length>=2?'Search results':'Popular games'}>{q.data&&<span className="count-label">{q.data.items.length} games</span>}</SectionHead>{query.trim().length===1&&<p>Enter at least two characters to search.</p>}<State {...q} empty={!q.data?.items.length}/><div className={'grid '+(select?'selection-grid':'')}>{q.data?.items.map(g=><Card key={g.item_idx} game={g} select={select}/>)}</div></div>{select&&<SelectionPanel/>}</div></>;
}
function Results(){const {games}=useContext(PreferencesContext);return games.length<3?<div className="state"><div className="state-icon"><Heart/></div><h2>Choose your favorite games first</h2><p>Pick 3–5 games to get your personal recommendations.</p><Link className="button" to="/preferences">Choose games <ArrowRight size={16}/></Link></div>:<ResultList games={games}/>}
function ResultList({games}:{games:Game[]}){
  const q=useLoad<Recommendations>(s=>api.recommend(games.map(g=>g.item_idx),s),[games.map(g=>g.item_idx).join(',')]);const popular=q.data?.source==='popularity';
  return <><div className="page-heading result-heading"><span className="eyebrow pill"><Sparkles size={15}/> CURATED FOR YOU</span><h1 className="page-title">Your next adventure <em>starts here.</em></h1><p className="lead">Recommendations based on your selected games.</p></div>
  <div className="summary"><div><div className="panel-kicker">YOUR PREFERENCES</div><h3>Based on {games.length} selected games</h3><div className="summary-games">{games.map(g=><Link key={g.item_idx} to={'/games/'+g.item_idx} className="summary-game"><Cover game={g}/><span>{g.title}</span></Link>)}</div></div><Link className="button secondary" to="/preferences"><SlidersHorizontal size={16}/> Edit preferences</Link></div>
  <SectionHead title={popular?'Popular games':'Recommended for you'} subtitle={popular?'Showing popular games as a fallback.':'Ranked by the recommendation engine.'}>{q.data&&<span className="count-label">{q.data.items.length} games</span>}</SectionHead>{q.data?.warnings?.map((w,i)=><p className="warning" role="status" key={i}><AlertCircle size={17}/>{w}</p>)}<State {...q} empty={!q.data?.items.length}/><div className="grid">{q.data?.items.map(g=><Card key={g.item_idx} game={g}/>)}</div></>;
}
function Detail(){
 const {id}=useParams();const q=useLoad(s=>api.detail(Number(id),s),[id]);const {games,toggle}=useContext(PreferencesContext);const g=q.data;const chosen=games.some(x=>x.item_idx===g?.item_idx);
 return <><Link className="quiet" to="/explore"><ArrowLeft size={18}/> Back to explore</Link><State {...q}/>{g&&<div className="detail"><Cover game={g}/><div className="detail-copy"><span className="eyebrow"><Gamepad2 size={16}/> GAME DETAILS</span><h1 className="page-title">{g.title}</h1><div className="detail-meta"><div><span>Platform</span><h3>{g.platform||'Unavailable'}</h3></div><div><span>Publisher / store</span><h3>{g.store||'Unavailable'}</h3></div></div><p>Catalog price</p><h2 className="detail-price">{price(g.price)}</h2><p className="price-note">Price recorded in the dataset, not a live store offer.</p><div className="actions"><button onClick={()=>toggle(g)} disabled={!chosen&&games.length>=5}>{chosen?<Check size={17}/>:<Plus size={17}/>} {chosen?'Remove from preferences':'Add to preferences'}</button><Link className="quiet" to="/preferences">View preferences <ChevronRight size={16}/></Link></div></div></div>}</>;
}
function ScrollTop(){const {pathname}=useLocation();useEffect(()=>window.scrollTo({top:0,behavior:'instant'}),[pathname]);return null}
function App(){
 const [games,setGames]=useState<Game[]>(()=>{try{const x=JSON.parse(sessionStorage.getItem('gamerec-preferences')||'[]');return Array.isArray(x)?x.filter(g=>Number.isInteger(g.item_idx)).slice(0,5):[]}catch{return []}});
 useEffect(()=>{try{sessionStorage.setItem('gamerec-preferences',JSON.stringify(games))}catch{}},[games]);const toggle=(g:Game)=>setGames(old=>old.some(x=>x.item_idx===g.item_idx)?old.filter(x=>x.item_idx!==g.item_idx):old.length<5?[...old,g]:old);
 const {pathname}=useLocation();const forYou=pathname==='/preferences'||pathname==='/recommendations';
 return <PreferencesContext.Provider value={{games,toggle}}><ScrollTop/><div className="site-header"><header><Link className="brand" to="/"><span className="brand-icon"><Gamepad2 size={23}/></span> GameRec<span>AI</span></Link><nav><NavLink end to="/">Home</NavLink><NavLink to="/explore">Explore</NavLink><Link className={forYou?'active':''} aria-current={forYou?'page':undefined} to={games.length>=3?'/recommendations':'/preferences'}>For you {games.length>0&&<small>{games.length}</small>}</Link></nav><Link className="button header-cta" to="/preferences">{games.length?'Edit preferences':'Get started'} <ArrowRight size={16}/></Link></header></div><main><Routes><Route path="/" element={<Home/>}/><Route path="/explore" element={<Catalog key="explore"/>}/><Route path="/preferences" element={<Catalog key="preferences" select/>}/><Route path="/recommendations" element={<Results/>}/><Route path="/games/:id" element={<Detail/>}/><Route path="*" element={<div className="state"><h2>Page not found</h2><Link className="button" to="/">Back to home</Link></div>}/></Routes></main><footer><div><Link className="brand footer-brand" to="/"><Gamepad2 size={19}/> GameRec<span>AI</span></Link><p>Game discovery, personalized.</p></div><div className="footer-right"><span>Interdisciplinary Project</span><span><Layers size={14}/> Hybrid recommendation system</span></div></footer></PreferencesContext.Provider>;
}
createRoot(document.getElementById('root')!).render(<BrowserRouter><App/></BrowserRouter>);
