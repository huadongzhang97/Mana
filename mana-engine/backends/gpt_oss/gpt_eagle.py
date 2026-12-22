"""GPT-OSS model adapter with optional native EAGLE-3 generation."""
from mana_engine.adapters.gpt_oss.gpt_oss import GptOssModel


class GptEagleModel(GptOssModel):
    def configure_aux(self, output_layers):
        self.aux_layers=tuple(output_layers)
        if len(self.aux_layers)!=3 or any(i<0 or i+1>=self.config['num_hidden_layers'] for i in self.aux_layers):
            raise ValueError('EAGLE requires three internal target output layers')
        self.aux_norms={self.store.tensor('model.layers.%d.input_layernorm.weight'%(i+1)).data_ptr():j
                        for j,i in enumerate(self.aux_layers)}
        self.collect_aux=False
        self.last_aux=None

    def enable_eagle(self, directory, depth=3):
        from mana_engine.backends.gpt_oss.gpt_eagle_draft import EagleDraft
        from mana_engine.backends.gpt_oss.hf_gpt_eagle import NativeEagle
        if self.position or getattr(self,'eagle',None) is not None:
            raise RuntimeError('Configure EAGLE once, before the first prompt')
        if not self.native_decoder or self.attention_backend!='efficient':
            raise ValueError('EAGLE requires native decoding and efficient attention')
        self.eagle_enabled=False
        self.eagle_draft=EagleDraft(directory,self.torch,self.embedding,self.context)
        self.configure_aux(self.eagle_draft.layers)
        self.eagle_aux=self.torch.empty((self.context,3*self.config['hidden_size']),
                                       device=self.device,dtype=self.dtype)
        self.eagle_ids=[]
        self.eagle=NativeEagle(self,self.eagle_draft,depth)
        self.eagle_enabled=True

    def _norm(self,x,weight):
        if getattr(self,'collect_aux',False):
            slot=self.aux_norms.get(weight.data_ptr())
            if slot is not None:self.aux_parts[slot].append(x.clone())
        return super()._norm(x,weight)

    def forward(self,ids,all_logits=False):
        if getattr(getattr(self,'eagle',None),'active',False):
            raise RuntimeError('Cannot forward while native EAGLE owns the model')
        if not hasattr(self,'aux_layers'):return super().forward(ids,all_logits)
        native=self.native_decoder and len(ids)==1
        self.aux_parts=[[] for _ in self.aux_layers]
        self.collect_aux=not native
        before=self.position
        try:
            logits=super().forward(ids,all_logits=all_logits)
            if native:
                self.last_aux=self.torch.cat([self._native_decoder.graphs.pre[i+1].static_inputs[0]
                                              for i in self.aux_layers],dim=-1)
            else:
                parts=[self.torch.cat(group) for group in self.aux_parts]
                if any(x.shape[0]!=len(ids) for x in parts):raise RuntimeError('Incomplete target auxiliary capture')
                self.last_aux=self.torch.cat(parts,dim=-1)
            if getattr(self,'eagle_enabled',False):
                if len(self.eagle_ids)!=before:raise RuntimeError('EAGLE prefix history mismatch')
                self.eagle_aux[before:self.position].copy_(self.last_aux)
                self.eagle_ids.extend(ids.tolist() if hasattr(ids,'tolist') else ids)
            return logits
        finally:self.collect_aux=False;self.aux_parts=[]

    def release_native_epoch(self):
        eagle=getattr(self,'eagle',None)
        if eagle is not None:eagle.release_epoch()
        super().release_native_epoch()

    def reset(self):
        super().reset()
        if hasattr(self,'eagle_ids'):self.eagle_ids.clear()

    def truncate(self,position):
        super().truncate(position)
        if hasattr(self,'eagle_ids'):del self.eagle_ids[position:]

    def prepare_generation_budget(self,max_tokens):
        if not getattr(self,'eagle_enabled',False):return super().prepare_generation_budget(max_tokens)
        if self.position+max_tokens>self.context:raise ValueError('EAGLE generation exceeds context')

    def prepare_generation(self):
        if not getattr(self,'eagle_enabled',False):return super().prepare_generation()
        if self._prefill_pipeline is not None:self._prefill_pipeline.release_workspace()
        self.release_native_epoch()
        if len(self.eagle_ids)!=self.position or self.position<1:raise RuntimeError('Incomplete EAGLE prefix')
        self.eagle_draft.reset()
        # Rebuild the draft prefix in bounded chunks. Target KV is retained;
        # target features need no target-model recomputation on a cache hit.
        for first in range(0,self.position-1,128):
            last=min(first+128,self.position-1)
            self.eagle_draft.advance(self.eagle_aux[first:last],self.eagle_ids[first+1:last+1])
        self.eagle.prepare_epoch()

    def generate_native(self,logits,max_tokens,eos=(),on_token=None):
        if not getattr(self,'eagle_enabled',False):return super().generate_native(logits,max_tokens,eos,on_token)
        first=self.position
        result=self.eagle.generate(logits,self.eagle_aux[first-1:first],max_tokens,eos,on_token,
                                  force_reject=getattr(self,'eagle_force_reject',False))
        self.eagle_aux[first:self.position].copy_(result.pop('committed_aux'))
        self.eagle_ids.extend(result['consumed_ids'])
        return result

    def native_stats(self):
        result=super().native_stats()
        eagle=getattr(self,'eagle',None)
        if eagle is not None:
            result.update({'eagle_'+k:v for k,v in eagle.last_report.items()})
            result['eagle_enabled']=self.eagle_enabled
        return result

    def close(self):
        eagle=getattr(self,'eagle',None)
        if eagle is not None:eagle.close();self.eagle=None
        super().close()
