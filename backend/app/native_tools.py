"""Native Chat Completions tool transport; no function is executed by this module."""
import copy
import json
from app.model_options import connection_for,model_entry
from app.research_store import content_hash


def native_definitions(definitions,strict=False):
    def normalize(schema):
        if isinstance(schema,dict):
            schema.pop('default',None)
            if schema.get('type')=='object':
                schema['additionalProperties']=False
                schema['required']=list(schema.get('properties',{}))
            for value in schema.values():normalize(value)
        elif isinstance(schema,list):
            for value in schema:normalize(value)
    tools=[]
    for definition in definitions:
        function=copy.deepcopy(definition)
        if strict:
            normalize(function['parameters']);function['strict']=True
        tools.append({'type':'function','function':function})
    return tools


def capability_key(model):
    route=connection_for(model,'chat')
    return content_hash([route['provider'],route['base_url'],route['api_model'],model_entry(model,'chat'),'native-tools-v1'])


async def resolve_protocol(model,requested):
    if requested!='auto':return requested
    from app.config import settings
    if settings.database_url:
        from app.job_store import transaction
        async with transaction() as c:
            row=await(await c.execute('SELECT verified FROM native_tool_capabilities WHERE id=%s',(capability_key(model),))).fetchone()
        if row and row['verified']:return 'native'
    return 'json'


def parse_message(message,finish_reason,definitions):
    if finish_reason=='length':raise ValueError('output_token_limit_reached')
    if getattr(message,'refusal',None):raise ValueError('model_refused_tool_turn')
    calls=message.tool_calls or []
    if len(calls)>4:raise ValueError('native_tool_call_limit_exceeded')
    ids=[call.id for call in calls]
    if len(ids)!=len(set(ids)):raise ValueError('duplicate_native_tool_call_id')
    allowed={item['function']['name']:item for item in definitions}
    normalized=[]
    for call in calls:
        if call.type!='function' or call.function.name not in allowed or not call.id:
            raise ValueError('invalid_native_tool_call')
        try:arguments=json.loads(call.function.arguments)
        except (ValueError,TypeError):raise ValueError('invalid_native_tool_arguments') from None
        if not isinstance(arguments,dict):raise ValueError('invalid_native_tool_arguments')
        normalized.append({'id':call.id,'type':'function','function':{'name':call.function.name,'arguments':json.dumps(arguments,ensure_ascii=False)}})
    if not calls and finish_reason!='stop':raise ValueError('invalid_native_finish_reason')
    if not calls and not message.content:raise ValueError('empty_native_tool_turn')
    return {'role':'assistant','content':message.content,'tool_calls':normalized} if calls else {'role':'assistant','content':message.content}
