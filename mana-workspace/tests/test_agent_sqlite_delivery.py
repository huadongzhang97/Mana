import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from mana.agent.completion import Completion, python_body_digest
from mana.agent.extended_tools import AgentTools
from mana.agent.protocol import validate_call


class SQLiteDeliveryTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.work=self.root/'workspace'
        self.work.mkdir()
        (self.work/'orders.csv').write_text('sku,day,qty\n001,2026-01-01,3\n001,2026-01-03,9\n',encoding='utf-8')
        self.config=dict(workspace=str(self.work),task='Create a SQLite database from CSV',permission_mode='ask')
        self.tools=AgentTools(self.config,self.root/'run',interact=lambda kind,payload:dict(approved=True))

    def invoke(self,view,**changes):
        args=dict(path='sales.db',files=['orders.csv'],views=[dict(name='sales',query=view)])
        args.update(changes)
        call=validate_call('create_sqlite_database',args,self.tools.definitions)
        return self.tools.execute(call)

    def test_calendar_and_line_views_and_no_clobber(self):
        self.assertIn('create_sqlite_database',[d['function']['name'] for d in self.tools.context_definitions([])])
        q="SELECT sku, total(qty)/(SELECT julianday(MAX(day))-julianday(MIN(day))+1 FROM orders) AS average_sales FROM orders GROUP BY sku"
        out=self.invoke(q)
        self.assertTrue(out['ok'],out)
        self.assertEqual(out['objects']['sales']['sample'],[['001',4.0]])
        self.assertFalse(self.invoke(q)['ok'])
        out=self.invoke('SELECT sku,avg(qty) FROM orders GROUP BY sku',path='lines.db')
        self.assertEqual(out['objects']['sales']['sample'],[['001',6.0]])

    def test_failure_and_denial_publish_nothing(self):
        for q in ["SELECT bad FROM orders","SELECT 1; DROP TABLE orders","SELECT load_extension('missing')","SELECT * FROM sqlite_master"]:
            self.assertFalse(self.invoke(q)['ok'])
            self.assertEqual([p.name for p in self.work.iterdir()],['orders.csv'])
        self.tools.interact=lambda kind,payload:dict(approved=False)
        self.assertFalse(self.invoke('SELECT 1')['ok'])
        self.assertFalse((self.work/'sales.db').exists())
        ro=AgentTools(dict(self.config,read_only=True),self.root/'readonly')
        self.assertNotIn('create_sqlite_database',[d['function']['name'] for d in ro.definitions])

    def test_user_confirmed_calendar_period_includes_days_without_any_rows(self):
        self.tools.reporting_calendar_fields={'average_sales'}
        self.assertFalse(self.invoke('SELECT sku,total(qty)/count(DISTINCT sku) AS average_sales FROM orders GROUP BY sku')['ok'])
        self.assertFalse((self.work/'sales.db').exists())
        out=self.invoke('SELECT sku,total(qty)/calendar_days("orders"."day") AS average_sales FROM orders GROUP BY sku')
        self.assertTrue(out['ok'],out)
        with sqlite3.connect(self.work/'sales.db') as db:
            db.execute("INSERT INTO orders VALUES ('different','2026-01-06',8)")
            self.assertEqual(db.execute("SELECT average_sales FROM sales WHERE sku='001'").fetchone(),(2,))
        for i,term in enumerate(('(julianday(MAX(o.day)) - julianday(MIN(o.day)) + 1)',
                                 '(julianday(date(MAX(o.day)))-julianday(date(MIN(o.day)))+1)',
                                 'COUNT(DISTINCT o.day)')):
            q=f'SELECT o.sku, ROUND(total(qty)/{term}, 2) AS average_sales FROM orders o GROUP BY o.sku'
            out=self.invoke(q,path=f'group-{i}.db')
            self.assertTrue(out['ok'],out)
            self.assertEqual(out['objects']['sales']['sample'],[['001',4]])

    def test_corrected_script_supersedes_only_matching_failed_body(self):
        task=Completion('Create a database')
        body="print('done')"
        failure=dict(argv=['python','-c',body+'\n"'])
        task.record('exec_command',failure,dict(ok=True,status='completed',exit_code=1,output='SyntaxError: unterminated string literal'),'failed')
        task=Completion('Create a database',task.checkpoint())
        for digest,cwd in [(python_body_digest('print(1)'),'.'),(python_body_digest(body),'elsewhere')]:
            task.record('exec_command',dict(argv=['python','fix.py'],cwd=cwd),dict(ok=True,status='completed',exit_code=0,executed_python_body_sha256=digest))
            self.assertTrue(task.unresolved)
        task.record('exec_command',dict(argv=['python','fix.py']),dict(ok=True,status='completed',exit_code=0,executed_python_body_sha256=python_body_digest(body)))
        self.assertFalse(task.unresolved)
        self.assertFalse(task.failed_exec)

