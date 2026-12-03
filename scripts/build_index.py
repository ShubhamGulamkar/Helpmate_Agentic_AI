from helpmate.service import get
if __name__=="__main__":
 rt=get();print("Index ready:",len(rt["retriever"].docs),"documents")
