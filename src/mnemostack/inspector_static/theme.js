// Theme: Light, Dark or System (the default, follows the OS). Loaded as a blocking script before app.css,
// so the first paint already has the right theme. Remembered per browser, not per key or tenant.
(function(){
  "use strict";
  var KEY="mnemostack.theme", CHOICES=["light","dark","system"], root=document.documentElement;
  var mq=window.matchMedia?window.matchMedia("(prefers-color-scheme: dark)"):null;
  function stored(){try{var v=localStorage.getItem(KEY);return CHOICES.indexOf(v)>=0?v:"system";}catch(e){return "system";}}
  var choice=stored();
  function resolved(){return choice==="system"?(mq&&mq.matches?"dark":"light"):choice;}
  // repaint at once: transitions are held for the frame the attribute changes in
  function apply(){
    var t=resolved();if(root.getAttribute("data-theme")===t)return;
    root.classList.add("theme-switching");root.setAttribute("data-theme",t);
    document.dispatchEvent(new CustomEvent("themechange",{detail:{theme:t}}));
    var done=function(){root.classList.remove("theme-switching");};
    if(window.requestAnimationFrame)requestAnimationFrame(function(){requestAnimationFrame(done);});else setTimeout(done,50);
  }
  apply();
  if(mq){var onOs=function(){if(choice==="system")apply();};
    if(mq.addEventListener)mq.addEventListener("change",onOs);else if(mq.addListener)mq.addListener(onOs);}
  function radios(){return Array.prototype.slice.call(document.querySelectorAll("#theme-switch [data-theme-choice]"));}
  function sync(){radios().forEach(function(b){var on=b.getAttribute("data-theme-choice")===choice;
    b.setAttribute("aria-checked",on?"true":"false");b.tabIndex=on?0:-1;});}
  function set(v){if(CHOICES.indexOf(v)<0)return;choice=v;try{localStorage.setItem(KEY,v);}catch(e){}apply();sync();}
  // another tab of the console changed it
  window.addEventListener("storage",function(e){if(e.key===KEY||e.key===null){choice=stored();apply();sync();}});
  function wire(){
    var g=document.getElementById("theme-switch");if(!g)return;
    g.addEventListener("click",function(e){var b=e.target.closest&&e.target.closest("[data-theme-choice]");
      if(b)set(b.getAttribute("data-theme-choice"));});
    // one Tab stop; arrows move and apply, as in any radio group. Kept away from the page shortcuts.
    g.addEventListener("keydown",function(e){
      if(e.altKey||e.ctrlKey||e.metaKey)return;   // Alt+arrows stay browser Back and Forward
      var list=radios(),i=CHOICES.indexOf(choice),n=list.length,j=-1;
      if(e.key==="ArrowRight"||e.key==="ArrowDown")j=(i+1)%n;
      else if(e.key==="ArrowLeft"||e.key==="ArrowUp")j=(i+n-1)%n;
      else if(e.key==="Home")j=0;else if(e.key==="End")j=n-1;
      else if(e.key===" "||e.key==="Enter"){var b=e.target.closest&&e.target.closest("[data-theme-choice]");
        if(b){e.preventDefault();e.stopPropagation();set(b.getAttribute("data-theme-choice"));}return;}
      else{if(e.key.length===1&&e.key!=="/")e.stopPropagation();return;}   // "/" still jumps to search
      e.preventDefault();e.stopPropagation();set(CHOICES[j]);list[j].focus();
    });
    sync();
  }
  if(document.readyState==="loading")document.addEventListener("DOMContentLoaded",wire);else wire();
})();
