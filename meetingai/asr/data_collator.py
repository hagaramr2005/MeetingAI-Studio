from dataclasses import dataclass
@dataclass
class SpeechCollator:
    processor: object
    decoder_start_token_id: int
    def __call__(self,features):
        import torch
        batch=self.processor.feature_extractor.pad([{'input_features':x['input_features']} for x in features],return_tensors='pt')
        labels=self.processor.tokenizer.pad([{'input_ids':x['labels']} for x in features],return_tensors='pt')
        ids=labels['input_ids'].masked_fill(labels['attention_mask'].ne(1),-100)
        if ids.shape[1] and (ids[:,0]==self.decoder_start_token_id).all(): ids=ids[:,1:]
        batch['labels']=ids; return batch
