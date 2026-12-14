import sqlite3
import unittest
import graph_profile as graph


class TraceTest(unittest.TestCase):
    def test_sparse_attention_accounts_for_partial_tail_but_not_the_whole_window(self):
        # The first 2048 rows are dense. The next four see 2049, 2050, 2051 and 2048 KV rows.
        rows = 2048 * 2049 // 2 + 2049 + 2050 + 2051 + 2048
        self.assertEqual(graph.kv_bytes(2052), rows * 10 * 2 * 256 * 2 * 2)

    def test_parallel_gpu_time_is_not_the_sum_of_kernel_durations(self):
        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        db.executescript('''CREATE TABLE StringIds(id INTEGER, value TEXT);
        INSERT INTO StringIds VALUES(1,'attention'),(2,'expert');
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,shortName INTEGER,graphNodeId INTEGER,gridX INTEGER);
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(0,9000000,1,76,10),(5000000,12000000,2,77,10),(13000000,14000000,1,NULL,20);
        ''')
        stats = graph.summarize(db)
        self.assertEqual(stats['graph_nodes'], 2)
        self.assertEqual((stats['busy_ms'],stats['summed_ms']), (13.0,17.0))
        self.assertEqual(stats['kernels'][0], ['attention',2,10.0])
        db.execute('UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET graphNodeId=NULL')
        self.assertEqual(graph.summarize(db)['graph_nodes'], 0)
        db.execute('DROP TABLE CUPTI_ACTIVITY_KIND_KERNEL')
        with self.assertRaises(ValueError):
            graph.summarize(db)
