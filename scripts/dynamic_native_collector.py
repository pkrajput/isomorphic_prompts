"""Same canonical opcode mapping as the pilot, with a native counter callback."""
import dis
import sys
import types
import dynamic_native


def instructions(code):
    # dis formats constants even though the counter only uses opcode/offset.
    # A valid large hexadecimal literal can exceed the decimal repr limit.
    # Relax it only during inspection; restore it before candidate execution.
    limit=sys.get_int_max_str_digits()
    try:
        sys.set_int_max_str_digits(0)
        return list(dis.get_instructions(code,adaptive=False,show_caches=True))
    finally:
        sys.set_int_max_str_digits(limit)


class NativeCollector:
    def __init__(self, unit, start=None, end=None, regions=None):
        self.units=[];self.entries=[]
        stack=[unit]
        while stack:
            code=stack.pop();self.units.append(code)
            mapping=bytearray(len(code.co_code));mask=bytearray(len(code.co_code))
            for ins in instructions(code):
                line=ins.positions.lineno
                allowed=(line is not None and any(a <= line <= b for a,b in regions)) if regions is not None else (start is None or line is not None and start <= line <= end)
                mapping[ins.offset]=ins.opcode
                mask[ins.offset]=allowed
            self.entries.append((code,bytes(mapping),bytes(mask)))
            stack.extend(c for c in code.co_consts if isinstance(c,types.CodeType))
        dynamic_native.configure(self.entries)

    def reset(self):dynamic_native.reset()
    def start(self):
        sys.monitoring.use_tool_id(3,'emse-dynamic-full')
        sys.monitoring.register_callback(3,sys.monitoring.events.INSTRUCTION,dynamic_native.instruction)
        for code in self.units:sys.monitoring.set_local_events(3,code,sys.monitoring.events.INSTRUCTION)
    def stop(self):sys.monitoring.free_tool_id(3)
    def result(self):
        values=dynamic_native.counts()
        return {'instruction_count':sum(values),'opcodes':{dis.opname[i]:n for i,n in enumerate(values) if n}}
