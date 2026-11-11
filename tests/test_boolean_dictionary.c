/**
 * @file test_boolean_dictionary.c
 * @brief Dictionary pages are rejected for physical types without a value width
 */

#include <carquet/carquet.h>
#include "reader/reader_internal.h"
#include "thrift/parquet_types.h"
#include "test_helpers.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

extern carquet_status_t carquet_read_dictionary_page(
    carquet_column_reader_t* reader, uint8_t* page_data, size_t page_size,
    const parquet_dictionary_page_header_t* header,
    carquet_data_ownership_t ownership, carquet_error_t* error);

static int test_boolean_dictionary(void) {
    uint8_t payload[16] = {0};
    parquet_dictionary_page_header_t h;
    memset(&h, 0, sizeof(h));
    h.num_values = 4;
    h.encoding = CARQUET_ENCODING_PLAIN;

    /* Control: an INT32 dictionary of four values is still accepted. */
    carquet_column_reader_t cr;
    memset(&cr, 0, sizeof(cr));
    cr.type = CARQUET_PHYSICAL_INT32;
    carquet_error_t err = CARQUET_ERROR_INIT;
    if (carquet_read_dictionary_page(&cr, payload, sizeof(payload), &h,
                                     CARQUET_DATA_VIEW, &err) != CARQUET_OK ||
        !cr.has_dictionary || cr.dictionary_count != 4)
        TEST_FAIL("boolean_dictionary", "INT32 dictionary rejected");

    memset(&cr, 0, sizeof(cr));
    cr.type = CARQUET_PHYSICAL_BOOLEAN;
    carquet_error_clear(&err);
    h.num_values = 1000000;
    if (carquet_read_dictionary_page(&cr, payload, sizeof(payload), &h,
                                     CARQUET_DATA_VIEW, &err) == CARQUET_OK)
        TEST_FAIL("boolean_dictionary", "BOOLEAN dictionary accepted");
    if (cr.has_dictionary)
        TEST_FAIL("boolean_dictionary", "rejected dictionary left installed");

    TEST_PASS("boolean_dictionary");
    return 0;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int failures = 0;
    failures += test_boolean_dictionary();
    if (failures) {
        printf("%d test(s) failed\n", failures);
        return 1;
    }
    printf("All tests passed\n");
    return 0;
}
