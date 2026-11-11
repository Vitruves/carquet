/**
 * @file test_retained_pages.c
 * @brief Retained page bytes of a column reader are bounded
 */

#include <carquet/carquet.h>
#include "reader/reader_internal.h"
#include "test_helpers.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int test_retained_page_cap(void) {
    carquet_column_reader_t cr;
    memset(&cr, 0, sizeof(cr));
    const size_t chunk = 256u * 1024 * 1024;

    for (int i = 0; i < 4; i++) {
        if (!carquet_column_retain_page(&cr, NULL, chunk)) {
            carquet_column_clear_retained_pages(&cr);
            printf("[SKIP] retained_page_cap: cannot reserve 1 GiB of address space\n");
            return 0;
        }
    }
    /* 1 GiB is held: one more byte must be refused. */
    uint8_t* over = carquet_column_retain_page(&cr, NULL, 1);
    carquet_column_clear_retained_pages(&cr);
    if (over) TEST_FAIL("retained_page_cap", "retained more than the cap");

    /* The flush resets the budget. */
    uint8_t* again = carquet_column_retain_page(&cr, (const uint8_t*)"abcd", 4);
    bool ok = again && memcmp(again, "abcd", 4) == 0;
    carquet_column_clear_retained_pages(&cr);
    if (!ok) TEST_FAIL("retained_page_cap", "budget not reset by the flush");

    /* Releasing the pages read gives their bytes back too. */
    uint8_t* big = carquet_column_retain_page(&cr, NULL, chunk);
    if (!big) {
        printf("[SKIP] retained_page_cap: cannot reserve 256 MiB of address space\n");
        return 0;
    }
    carquet_column_release_pages(&cr);
    ok = cr.retained_pages == NULL && cr.retained_total == 0;
    carquet_column_clear_retained_pages(&cr);
    carquet_column_free_spare_pages(&cr);
    if (!ok) TEST_FAIL("retained_page_cap", "budget not reset by the release");

    TEST_PASS("retained_page_cap");
    return 0;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int failures = 0;
    failures += test_retained_page_cap();
    if (failures) {
        printf("%d test(s) failed\n", failures);
        return 1;
    }
    printf("All tests passed\n");
    return 0;
}
