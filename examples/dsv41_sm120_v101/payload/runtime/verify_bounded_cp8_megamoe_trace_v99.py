"""Verify cross-rank replay geometry and actual token-ID bytes from diagnostics."""
import json
from pathlib import Path

def verify(run, epochs):
    run=Path(run)
    states=[json.loads((run/'bounded_replay_audit'/f'rank{i}.json').read_text()) for i in range(8)]
    for rank,state in enumerate(states):
        assert state['rank']==state['cp_rank']==rank and state['failures']==0
        assert state['model_sha256']=='94ad7541a3a7bc9a13c8d0b4ef57ea82de71a6281166c851d028281569cac968'
    verified=[]
    for epoch in epochs:
        phases=[s['phases'][epoch] for s in states]
        lengths=[len(s['records']) for s in phases]
        assert min(lengths)>0 and len(set(lengths))==1,(epoch,lengths)
        for i in range(lengths[0]):
            records=[s['records'][i] for s in phases]
            first=records[0];lens=first['extend_lens'];ids=first['full_input_ids']
            assert len(ids)==sum(lens)
            logical=[];offset=0
            for length in lens:
                logical.extend(range(offset+max(0,length-128),offset+length));offset+=length
            per_rank=[[ids[k] for k in logical if k%8==r] for r in range(8)]
            max_local=max(map(len,per_rank))
            expected_gathered=sum([part+[0]*(max_local-len(part)) for part in per_rank],[])
            for rank,record in enumerate(records):
                assert record['extend_lens']==lens and record['seq_lens']==first['seq_lens']
                assert record['tail_local_rows']==max_local
                assert record['tail_global_logical_rows']==len(logical)
                assert record['tail_counts']==list(map(len,per_rank))
                assert record['tail_local_ids']==per_rank[rank]+[0]*(max_local-len(per_rank[rank]))
                assert record['tail_gathered_ids']==expected_gathered
                assert set(record['layers'])==set(record['mega_layers'])==set(map(str,range(40)))
                for layer in range(40):
                    expected=record['full_local_rows'] if layer<=20 else max_local
                    assert record['layers'][str(layer)]==[expected,5120]
                    native=record['mega_layers'][str(layer)]
                    assert native['calls']==1 and native['rows']==[expected],(epoch,layer,native,expected)
                    assert native['top_k']==6 and native['shared_expert'] and native['protocol_error']==0 and native['grid_rule']=='bound'
            verified.append(dict(epoch=epoch,forward=i,full_rows=first['full_local_rows']*8,
                                 tail_rows=max_local*8,logical_tail_rows=len(logical),
                                 ranks=8,layers=40,global_token_ids_equal=True))
    return dict(status='passed_actual_cp8_decoder_replay_trace',rows=verified,states=states)
