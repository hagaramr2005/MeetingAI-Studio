TRAIN_SESSIONS=tuple('ES'+str(i) for i in (2002,2005,2006,2007,2008,2009,2010,2012,2013,2015,2016))
VAL_SESSIONS=('ES2003','ES2011'); TEST_SESSIONS=('ES2004','ES2014')
SPLITS={k:tuple(s+p for s in ss for p in 'abcd') for k,ss in zip(('train','validation','test'),(TRAIN_SESSIONS,VAL_SESSIONS,TEST_SESSIONS))}
ALL=tuple(sorted(sum(SPLITS.values(),())))
assert len(set(ALL))==60 and [len(v) for v in SPLITS.values()]==[44,8,8]
