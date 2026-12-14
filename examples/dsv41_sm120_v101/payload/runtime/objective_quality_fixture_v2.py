"""Deterministic, objectively graded diagnostics; not a standard model-quality suite."""
import argparse
import hashlib
import json
from pathlib import Path
import random

VERSION = 'objective_answers_v2'
SEED = 2026092701
LENGTHS = [51200,61440,71680,81920,92160,102400]


def digest(ids):
    return hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()


def short_tasks():
    rng=random.Random(SEED)
    cases=[]
    for i in range(12):
        a,b,c=rng.randrange(11,80),rng.randrange(3,19),rng.randrange(1,30)
        cases.append(dict(id=f'arithmetic_{i:02d}',kind='arithmetic',answer_type='integer',
                          question=f'Compute ({a} * {b}) - {c}. Give only the integer.',
                          expected=str(a*b-c),gold=dict(a=a,b=b,c=c)))
    for i in range(12):
        a,d,m=rng.randrange(3,19),rng.randrange(2,12),rng.randrange(2,5)
        cases.append(dict(id=f'word_problem_{i:02d}',kind='word_problem',answer_type='integer',
                          question=f'The red box has {a} coins. The blue box has {d} more coins than the red box. The green box has {m} times as many coins as the blue box. How many coins are in the green box? Give only the integer.',
                          expected=str((a+d)*m),gold=dict(a=a,d=d,m=m)))
    for i in range(12):
        values=[rng.randrange(1,30) for _ in range(5)]
        factor=rng.randrange(2,5);offset=rng.randrange(1,9)
        answer=sum(v*factor if v%2==0 else v-offset for v in values)
        question=f'What integer does this Python program print? Give only the integer.\nvalues = {values!r}\ns = 0\nfor v in values:\n    if v % 2 == 0:\n        s += v * {factor}\n    else:\n        s += v - {offset}\nprint(s)'
        cases.append(dict(id=f'code_trace_{i:02d}',kind='code_trace',answer_type='integer',question=question,
                          expected=str(answer),gold=dict(values=values,factor=factor,offset=offset)))
    for i in range(12):
        labels=['ALDER','BIRCH','CEDAR','ELM','FIR']
        order=rng.sample(labels,len(labels));start=rng.choice(labels);steps=rng.randrange(2,10)
        mapping={order[j]:order[(j+1)%len(order)] for j in range(len(order))}
        answer=start
        for _ in range(steps):answer=mapping[answer]
        question='The following directed links form a cycle: '+', '.join(f'{k} -> {v}' for k,v in mapping.items())+f'. Start at {start} and follow exactly {steps} links. Which label do you reach? Give only the label.'
        cases.append(dict(id=f'rule_following_{i:02d}',kind='rule_following',answer_type='text',question=question,
                          expected=answer,gold=dict(mapping=mapping,start=start,steps=steps)))
    return cases


def archive_tasks(isl,archive):
    rng=random.Random(SEED+isl*10+archive)
    a,b,c,d=[rng.randrange(10,200) for _ in range(4)]
    while b==a:b=rng.randrange(10,200)
    updated=rng.randrange(210,900)
    codes=[''.join(rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ') for _ in range(6)) for _ in range(3)]
    flags=[rng.randrange(2) for _ in range(3)]
    names=['AZURE','FERN','CEDAR']
    records=[dict(key=names[i],amount=v,code=codes[i],flag=flags[i],next=names[(i+1)%3],rev=1)
             for i,v in enumerate([a,b,c])]
    records.append(dict(key='PINE',amount=d,code='OLDPINE',flag=0,next='AZURE',rev=1))
    tasks=[
        ('code_lookup','text','What is the code of AZURE? Give only the code.',codes[0]),
        ('amount_lookup','integer','What is the amount of FERN? Give only the integer.',str(b)),
        ('two_record_sum','integer','What is the sum of the amounts of AZURE and CEDAR? Give only the integer.',str(a+c)),
        ('linked_lookup','text','Follow exactly two next links starting at AZURE. What is the code of the record you reach? Give only the code.',codes[2]),
        ('flag_count','integer','Among AZURE, FERN and CEDAR, how many have flag=1? Give only the integer.',str(sum(flags))),
        ('suffix_revision','integer','Use the highest revision number for PINE. What is its current amount? Give only the integer.',str(updated)),
        ('compare_records','text','Which key has the larger amount: AZURE or FERN? Give only that key.','AZURE' if a>b else 'FERN'),
        ('repeated_transform','integer','Start with x equal to the amount of CEDAR. Apply x = 2*x + 1 exactly three times. Give only the final integer.',str(8*c+7)),
    ]
    return records,dict(key='PINE',amount=updated,code='NEWPINE',flag=1,next='AZURE',rev=2),tasks


def verify_gold(fixture):
    for case in fixture['short_cases']:
        g=case['gold'];kind=case['kind']
        if kind=='arithmetic':answer=g['a']*g['b']-g['c']
        elif kind=='word_problem':answer=(g['a']+g['d'])*g['m']
        elif kind=='code_trace':
            answer=0
            for v in g['values']:answer+=v*g['factor'] if v%2==0 else v-g['offset']
        else:
            answer=g['start']
            for _ in range(g['steps']):answer=g['mapping'][answer]
        assert str(answer)==case['expected']
    for group in fixture['long_groups']:
        r={x['key']:x for x in group['records']};u=group['suffix_record']
        for case in group['cases']:
            k=case['kind']
            if k=='code_lookup':answer=r['AZURE']['code']
            elif k=='amount_lookup':answer=r['FERN']['amount']
            elif k=='two_record_sum':answer=r['AZURE']['amount']+r['CEDAR']['amount']
            elif k=='linked_lookup':answer=r[r[r['AZURE']['next']]['next']]['code']
            elif k=='flag_count':answer=sum(r[n]['flag']==1 for n in ['AZURE','FERN','CEDAR'])
            elif k=='suffix_revision':answer=max([r['PINE'],u],key=lambda x:x['rev'])['amount']
            elif k=='compare_records':answer=max(['AZURE','FERN'],key=lambda n:r[n]['amount'])
            else:
                answer=r['CEDAR']['amount']
                for _ in range(3):answer=2*answer+1
            assert str(answer)==case['expected']


def final_answer_question(question):
    import re
    question=re.sub(r'Give only[^.]*\.', '', question).strip()
    return question+'\nYou may reason briefly if needed. Finish with a single line FINAL: <answer>, replacing <answer> with just the requested integer, code, or label. Write nothing after that line.'


def build(model):
    from transformers import AutoTokenizer
    from sglang.srt.entrypoints.openai.encoding_dsv4 import encode_messages
    import sglang.srt.entrypoints.openai.encoding_dsv4 as codec
    tok=AutoTokenizer.from_pretrained(model,trust_remote_code=True)
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    chat=lambda s:enc(encode_messages([dict(role='user',content=s)],thinking_mode='chat'))
    fixture=dict(fixture_version=VERSION,seed=SEED,repetitions=2,long_groups=[],short_cases=[],
                 scope='Generated objective-answer diagnostics with repeated templates; not an independent statistical sample or comprehensive model-quality benchmark.',
                 generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 codec_sha256=hashlib.sha256(Path(codec.__file__).read_bytes()).hexdigest(),
                 tokenizer_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(model).glob('*')
                                  if p.is_file() and p.name in ['tokenizer.json','tokenizer_config.json','special_tokens_map.json','config.json']})
    for case in short_tasks():
        case=dict(case,question=final_answer_question(case['question']))
        ids=chat(case['question'])
        fixture['short_cases'].append(dict(case,prompt_ids=ids,prompt_sha256=digest(ids),max_tokens=512))
    head,tail=encode_messages([dict(role='user',content='__BODY__')],thinking_mode='chat').split('__BODY__')
    opening=enc(head+'Use the ledger records below to answer the final question. Ignore background entries and branch labels. For repeated keys use the record with the highest rev.\n<ledger>\n')
    filler=enc('Background entry: routine parcels arrived at the storage building. This entry has no ledger key or numerical fields.\n')
    def pad(ids,target):
        count=target-len(ids);assert count>=0
        return ids+(filler*(count//len(filler)+1))[:count]
    def record_text(r):return '\nRECORD '+ '; '.join(f'{k}={v}' for k,v in r.items())+'.\n'
    branch_ids=[enc(c) for c in 'ABCDEFGH']
    assert all(len(x)==1 for x in branch_ids) and len({x[0] for x in branch_ids})==8
    for isl in LENGTHS:
        prefix_len=int(isl*.92)
        for archive in range(2):
            records,updated,tasks=archive_tasks(isl,archive)
            ids=list(opening);positions=[]
            for fraction,record in zip([.05,.33,.67,.90],records):
                ids=pad(ids,int(isl*fraction));start=len(ids);chunk=enc(record_text(record));ids+=chunk
                positions.append(dict(key=record['key'],start=start,length=len(chunk)))
            prefix=pad(ids,prefix_len)
            group=dict(id=f'long_{isl}_archive{archive}',isl=isl,prefix_len=prefix_len,prefix_ids=prefix,
                       prefix_sha256=digest(prefix),records=records,record_positions=positions,suffix_record=updated,cases=[])
            for index,(kind,answer_type,question,expected) in enumerate(tasks):
                question=final_answer_question(question)
                ending=enc('\n</ledger>\n'+question+tail)
                # Different first suffix token forces common-prefix length exactly P.
                suffix=branch_ids[index]+enc(': branch label.\n')+enc(record_text(updated))
                suffix=pad(suffix,isl-prefix_len-len(ending))+ending
                full=prefix+suffix;assert len(full)==isl
                group['cases'].append(dict(id=f'{group["id"]}_{kind}',kind=kind,answer_type=answer_type,
                    question=question,expected=expected,suffix_ids=suffix,prompt_sha256=digest(full),max_tokens=512))
            assert len({c['suffix_ids'][0] for c in group['cases']})==8
            for pos,record in zip(positions,records):
                assert prefix[pos['start']:pos['start']+pos['length']]==enc(record_text(record))
            fixture['long_groups'].append(group)
    verify_gold(fixture)
    assert len(fixture['short_cases'])==48 and len(fixture['long_groups'])==12
    return fixture


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',default='/models/DeepSeek-V4.1-Flash');p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();fixture=build(a.model);a.output.write_text(json.dumps(fixture,ensure_ascii=False,separators=(',',':'))+'\n')
    print(json.dumps(dict(status='fixture_built_and_gold_verified',sha256=hashlib.sha256(a.output.read_bytes()).hexdigest(),short_cases=48,long_cases=96,repetitions=2,query_requests_per_configuration=288,prefix_warmups_per_configuration=24)))
