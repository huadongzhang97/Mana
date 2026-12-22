// Render model output using text nodes.
window.ManaMarkdown = {
  create(node, button, uiText, copy) {
    function inline(parent,text){for(const part of text.split(/(\*\*[^*]+\*\*|\x60[^\x60]+\x60)/g)){if(part.startsWith("**")&&part.endsWith("**"))parent.append(node("strong",part.slice(2,-2)));else if(part.startsWith("\x60")&&part.endsWith("\x60"))parent.append(node("code",part.slice(1,-1)));else parent.append(document.createTextNode(part))}}
    function markdown(parent,text,reasoning=""){
     parent.replaceChildren();
     if(reasoning){const details=node("details");details.append(node("summary",uiText("Reasoning")),node("div",reasoning));parent.append(details)}
     const thought=text.match(/<think>([\s\S]*?)(?:<\/think>|$)/);
     if(thought){const d=node("details");d.append(node("summary",uiText("Reasoning")),node("div",thought[1]));parent.append(d);text=text.replace(thought[0],"")}
     text=text.replace(/<\|(?:im_end|eot_id|endoftext)\|>/g,"");
     const parts=text.split(/\x60{3}/);
     parts.forEach((part,i)=>{
      if(i%2){const nl=part.indexOf("\n"),lang=nl>=0?part.slice(0,nl).trim():"",code=nl>=0?part.slice(nl+1):part;const pre=node("pre");pre.append(node("code",code),button(lang?lang+uiText(" · Copy"):uiText("Copy"),()=>copy(code)));parent.append(pre);return}
      let table=null;
      for(const line of part.split("\n")){
       if(/^\s*\|.+\|\s*$/.test(line)){if(/^\s*\|[\s:|-]+\|\s*$/.test(line))continue;if(!table){table=node("table");parent.append(table)}const row=node("tr");line.trim().slice(1,-1).split("|").forEach(cell=>{const td=node("td");inline(td,cell.trim());row.append(td)});table.append(row);continue}
       table=null;if(!line.trim())continue;let e;
       if(/^#{1,4} /.test(line)){e=node("h3");inline(e,line.replace(/^#{1,4} /,""))}
       else if(/^\s*[-*] /.test(line)){e=node("p");inline(e,"• "+line.replace(/^\s*[-*] /,""))}
       else{e=node("p");inline(e,line)}parent.append(e)
      }
     })
    }
    return markdown;
  }
};
