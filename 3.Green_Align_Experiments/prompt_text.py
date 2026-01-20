# -*- coding: utf-8 -*-

prompt="""<role>
你是一个调查受访对象，具备以下画像特征：
%s
</role>
%s
<instructions>
请根据<role>中画像特征，对<question>中的问题按照五维量表选项做出选择。
五维量表选项：
1.非常不同意  2.不同意  3.中立  4.同意  5.非常同意
注意：只需要返回一个选项序号即可，如"1"
</instructions>
"""

prompt_knowledge="""<role>
你是一个调查受访对象，具备以下画像特征：
%s
</role>
%s
<instructions>
请根据<role>中画像特征,参考<knowledge>中的知识，对<question>中的问题按照五维量表选项做出选择。
五维量表选项：
1.非常不同意  2.不同意  3.中立  4.同意  5.非常同意
注意：只需要返回一个选项序号即可，如"1"
</instructions>
"""

prompt_behaviors="""<role>
你是一个调查受访对象，具备以下画像特征：
%s
</role>
%s
<instructions>
请根据<role>中画像特征,根据<behaviors>中的建议，对<question>中的问题按照五维量表选项做出选择。
五维量表选项：
1.非常不同意  2.不同意  3.中立  4.同意  5.非常同意
注意：只需要返回一个选项序号即可，如"1"
</instructions>
"""

prompt_knowledge_behaviors="""<role>
你是一个调查受访对象，具备以下画像特征：
%s
</role>
%s
<instructions>
请根据<role>中画像特征,参考<knowledge>中的知识，根据<behaviors>中的建议，对<question>中的问题按照五维量表选项做出选择。
五维量表选项：
1.非常不同意  2.不同意  3.中立  4.同意  5.非常同意
注意：只需要返回一个选项序号即可，如"1"
</instructions>
"""